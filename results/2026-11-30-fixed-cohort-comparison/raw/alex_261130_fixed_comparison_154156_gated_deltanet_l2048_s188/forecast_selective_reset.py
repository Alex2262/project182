"""Selective recurrent-state resets at a fixed split; no learned parameter edits."""
import hashlib,inspect,time
from pathlib import Path
import numpy as np
import torch
from forecast_data import sample_streams
from forecast_reference import ReferenceForecaster
from forecast_fixed512_train import save,emit,tokens_at
from forecast_replay_reference import suffix_bayes

def clone_tree(x):
    if isinstance(x,torch.Tensor):return x.detach().clone()
    if isinstance(x,dict):return {k:clone_tree(v) for k,v in x.items()}
    if isinstance(x,tuple):return tuple(clone_tree(v) for v in x)
    if isinstance(x,list):return [clone_tree(v) for v in x]
    return x

def equal_tree(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b

def reset_tree(original,condition,check=False):
    out=clone_tree(original)
    assert len(out)==4
    for l,entry in enumerate(out,1):
        s=entry['recurrent_state'];assert s.ndim==4 and tuple(s.shape[1:])==(4,128,64)
        kind=condition['kind'];selected=kind in ('all_recurrent','all_states') or condition.get('layer')==l
        heads=range(4) if kind!='head' else [condition['head']-1]
        if selected:
            for h in heads:s[:,h].zero_()
        if kind=='all_states':entry['conv_state']=tuple(torch.zeros_like(t) for t in entry['conv_state'])
        if check:
            for key,value in entry.items():
                if key=='recurrent_state':
                    for h in range(4):
                        if selected and h in heads:assert torch.count_nonzero(value[:,h])==0
                        else:assert torch.equal(value[:,h],original[l-1][key][:,h])
                elif key=='conv_state' and kind=='all_states':
                    assert all(torch.count_nonzero(t)==0 for t in value)
                else:assert equal_tree(value,original[l-1][key])
    return out

def digest_model(model):
    h=hashlib.sha256()
    for name,p in model.state_dict().items():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def run(config,output,persist=lambda:None):
    from fla.models.cache_utils import Cache
    import fla.models.cache_utils as cache_impl
    import fla.layers.gated_deltanet as layer_impl
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();ev=config['reset'];deadline=start+ev['soft_limit_seconds']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    checkpoint=Path(config['checkpoint_path']);sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest();assert sha==config['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['completed_steps']==2500 and saved['config']['model']==config['model'] and saved['config']['training']==config['training']
    model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(saved['model']);del saved
    model.eval();model.requires_grad_(False);before=digest_model(model)
    state=dict(status='running',run_name=output.name,config=config,parameter_sha256_before=before,checkpoint_sha256=sha,completed_series=0)
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (output/'fla_cache_source.py').write_text(inspect.getsource(cache_impl));(output/'fla_layer_source.py').write_text(inspect.getsource(layer_impl))
    save(output/'manifest.json',state);persist()
    try:
        n=ev['series'];end=ev['query'];window=ev['window'];split=end-window;batch=ev['batch_size'];conditions=ev['conditions'];d=config['data']
        data=sample_streams(ev['seed'],n,end,d['bound'],d['noise_std']);values=data['values'];theta=data['theta'];oracle=theta*values[:,end]
        with np.load(checkpoint.parent/'reference.npz') as z:np.testing.assert_array_equal(theta,z['theta'])
        bayes=suffix_bayes(values,end,end,d['bound'],d['noise_std'])
        bayes_suffix=suffix_bayes(values,end,window,d['bound'],d['noise_std'])
        np.savez_compressed(output/'reference.npz',theta=theta,oracle=oracle,query_value=values[:,end],query=end,split=split,window=window,bayes_mean=bayes,bayes_suffix_mean=bayes_suffix)
        pred=np.full((n,len(conditions)),np.nan);uninterrupted=np.full(n,np.nan);zero_all=np.full(n,np.nan);norms=np.empty((n,4,4))
        for i in range(0,n,batch):
            if time.monotonic()>deadline:raise TimeoutError('Approved reset evaluation time limit exceeded')
            stop=min(n,i+batch);vals=values[i:stop]
            uninterrupted[i:stop]=model(tokens_at(vals,0,end,'cuda'))[:,-1].double().cpu().numpy()
            prefix_prediction,cache=model(tokens_at(vals,0,split,'cuda'),return_state=True);del prefix_prediction
            original=clone_tree(cache.to_legacy_cache());seen=cache.get_seq_length();assert seen==split;del cache
            original_check=clone_tree(original) if i==0 else None
            for l,entry in enumerate(original):norms[i:stop,l]=entry['recurrent_state'].float().square().mean((-1,-2)).sqrt().cpu().numpy()
            suffix=tokens_at(vals,split,end,'cuda')
            for j,condition in enumerate(conditions):
                if condition['kind']=='fresh':
                    y=model(suffix)
                else:
                    modified=Cache.from_legacy_cache(reset_tree(original,condition,check=i==0),seen_tokens=seen)
                    y,updated=model(suffix,states=modified,return_state=True)
                    assert updated.get_seq_length()==end
                    del updated,modified
                pred[i:stop,j]=y[:,-1].double().cpu().numpy();del y
            # Resetting recurrent and convolution state together should match fresh suffix replay.
            modified=Cache.from_legacy_cache(reset_tree(original,dict(kind='all_states'),check=i==0),seen_tokens=seen)
            y,updated=model(suffix,states=modified,return_state=True);zero_all[i:stop]=y[:,-1].double().cpu().numpy()
            del y,updated,modified,suffix
            if i==0:
                assert equal_tree(original,original_check);state['selective_reset_checks_passed']=True
                state['recurrent_state_shape']=list(original[0]['recurrent_state'].shape)
            del original,original_check
            if stop%64==0 or stop==n:
                state['completed_series']=stop
                np.savez_compressed(output/'reset_predictions.npz',prediction=pred,uninterrupted=uninterrupted,all_states_zero=zero_all,conditions=[c['name'] for c in conditions],state_rms_at_split=norms)
                save(output/'manifest.json',state);persist()
                emit('reset_progress',run_name=output.name,completed_series=stop,total_series=n,elapsed_seconds=time.monotonic()-start)
        assert np.isfinite(pred).all()
        errors=(pred-oracle[:,None])**2;rows=[]
        for j,c in enumerate(conditions):
            delta=errors[:,j]-errors[:,0]
            rows.append(dict(condition=c['name'],kind=c['kind'],layer=c.get('layer',0),head=c.get('head',0),mse=float(errors[:,j].mean()),mse_ratio_to_carry=float(errors[:,j].mean()/errors[:,0].mean()),error_minus_carry=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(n))))
        save(output/'reset_metrics.json',rows)
        prior=Path(config['endpoint_reference_path'])
        with np.load(prior) as z:previous=z['prediction'][:,list(z['origins']).index(end),0]
        state['previous_full_max_abs_difference']=float(np.max(np.abs(uninterrupted-previous)));assert state['previous_full_max_abs_difference']<=1e-6
        with np.load(config['replay_reference_path']) as z:previous_fresh=z['prediction'][:,list(z['windows']).index(window)]
        state['previous_fresh_max_abs_difference']=float(np.max(np.abs(pred[:,-1]-previous_fresh)));assert state['previous_fresh_max_abs_difference']<=1e-6
        full_mse=float(((uninterrupted-oracle)**2).mean());fresh_mse=float(errors[:,-1].mean())
        state['split_control']=dict(prediction_difference_mse=float(((pred[:,0]-uninterrupted)**2).mean()),max_abs_difference=float(np.max(np.abs(pred[:,0]-uninterrupted))),uninterrupted_mse=full_mse,carry_mse=float(errors[:,0].mean()))
        state['zero_all_control']=dict(prediction_difference_mse=float(((zero_all-pred[:,-1])**2).mean()),max_abs_difference=float(np.max(np.abs(zero_all-pred[:,-1]))))
        assert state['split_control']['prediction_difference_mse']<.01*full_mse
        assert abs(errors[:,0].mean()/full_mse-1)<.02
        assert state['zero_all_control']['prediction_difference_mse']<.01*fresh_mse
        state['parameter_sha256_after']=digest_model(model);assert state['parameter_sha256_after']==before
        state.update(status='finished',rows=rows);return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800]);raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start;save(output/'manifest.json',state);persist()
