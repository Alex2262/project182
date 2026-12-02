"""Fresh-cohort reset-position sweep for prespecified GDN layer-four heads."""
import hashlib,inspect,time
from pathlib import Path
import numpy as np
import torch
from forecast_data import sample_streams
from forecast_reference import ReferenceForecaster
from forecast_fixed512_train import save,emit,tokens_at
from forecast_replay_reference import suffix_bayes
from forecast_selective_reset import clone_tree,equal_tree,reset_tree,digest_model

@torch.no_grad()
def run(config,output,persist=lambda:None):
    from fla.models.cache_utils import Cache
    import fla.models.cache_utils as cache_impl
    import fla.layers.gated_deltanet as layer_impl
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();ev=config['reset_positions'];deadline=started+ev['soft_limit_seconds']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    checkpoint=Path(config['checkpoint_path']);sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest();assert sha==config['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['completed_steps']==2500 and saved['config']['model']==config['model'] and saved['config']['training']==config['training']
    model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(saved['model']);del saved
    model.eval();model.requires_grad_(False);before=digest_model(model)
    state=dict(status='running',run_name=output.name,config=config,parameter_sha256_before=before,checkpoint_sha256=sha,completed_windows=0)
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (output/'fla_cache_source.py').write_text(inspect.getsource(cache_impl));(output/'fla_layer_source.py').write_text(inspect.getsource(layer_impl))
    save(output/'manifest.json',state);persist()
    try:
        n=ev['series'];end=ev['query'];windows=ev['windows'];batch=ev['batch_size'];conditions=ev['conditions'];d=config['data']
        assert ev['seed']!=920000000
        data=sample_streams(ev['seed'],n,end,d['bound'],d['noise_std']);values=data['values'];theta=data['theta'];oracle=theta*values[:,end]
        with np.load(checkpoint.parent/'reference.npz') as z:assert not np.array_equal(theta,z['theta'])
        bayes=suffix_bayes(values,end,end,d['bound'],d['noise_std'])
        bayes_suffix=np.stack([suffix_bayes(values,end,w,d['bound'],d['noise_std'],nodes=256) for w in windows],1)
        np.savez_compressed(output/'reference.npz',theta=theta,oracle=oracle,query_value=values[:,end],query=end,windows=windows,bayes_mean=bayes,bayes_suffix_mean=bayes_suffix)
        state['cohort_sha256']=hashlib.sha256(theta.tobytes()+values[:,end].tobytes()).hexdigest()
        pred=np.full((n,len(windows),len(conditions)),np.nan);uninterrupted=np.full(n,np.nan);zero_checks=[];split_checks=[];rows=[]
        for i in range(0,n,batch):
            if time.monotonic()>deadline:raise TimeoutError('Approved evaluation time limit exceeded')
            uninterrupted[i:i+batch]=model(tokens_at(values[i:i+batch],0,end,'cuda'))[:,-1].double().cpu().numpy()
        full_error=(uninterrupted-oracle)**2;full_mse=float(full_error.mean())
        state['uninterrupted_mse']=full_mse;save(output/'manifest.json',state);persist()
        emit('reset_position_baseline',run_name=output.name,mse=full_mse,elapsed_seconds=time.monotonic()-started)
        for j,window in enumerate(windows):
            split=end-window
            if split==0:
                # There is no accumulated state before the first observation.
                pred[:,j,:]=uninterrupted[:,None]
                split_checks.append(dict(window=window,prediction_difference_mse=0.,max_abs_difference=0.,carry_mse=full_mse))
            else:
                zero_errors=[]
                for i in range(0,n,batch):
                    if time.monotonic()>deadline:raise TimeoutError('Approved evaluation time limit exceeded')
                    stop=min(n,i+batch);vals=values[i:stop]
                    y,cache=model(tokens_at(vals,0,split,'cuda'),return_state=True);del y
                    original=clone_tree(cache.to_legacy_cache());seen=cache.get_seq_length();assert seen==split;del cache
                    unchanged=clone_tree(original) if i==0 else None
                    suffix=tokens_at(vals,split,end,'cuda')
                    for k,condition in enumerate(conditions):
                        if condition['kind']=='fresh':y=model(suffix)
                        else:
                            modified=Cache.from_legacy_cache(reset_tree(original,condition,check=i==0),seen_tokens=seen)
                            y,updated=model(suffix,states=modified,return_state=True)
                            assert updated.get_seq_length()==end
                            del updated,modified
                        pred[i:stop,j,k]=y[:,-1].double().cpu().numpy();del y
                    if i==0:
                        modified=Cache.from_legacy_cache(reset_tree(original,dict(kind='all_states'),check=True),seen_tokens=seen)
                        y,updated=model(suffix,states=modified,return_state=True)
                        diff=y[:,-1].double().cpu().numpy()-pred[i:stop,j,-1]
                        zero_checks.append(dict(window=window,series=batch,max_abs_difference=float(np.max(np.abs(diff))),prediction_difference_mse=float(np.mean(diff**2))))
                        assert np.mean(diff**2)<.01*max(full_mse,float(np.mean((pred[i:stop,j,-1]-oracle[i:stop])**2)))
                        del y,updated,modified
                        assert equal_tree(original,unchanged)
                    del original,unchanged,suffix
                    if stop%128==0:emit('reset_position_progress',run_name=output.name,window=window,completed_series=stop)
                diff=pred[:,j,0]-uninterrupted;carry_mse=float(np.mean((pred[:,j,0]-oracle)**2))
                split_checks.append(dict(window=window,prediction_difference_mse=float(np.mean(diff**2)),max_abs_difference=float(np.max(np.abs(diff))),carry_mse=carry_mse))
                assert np.mean(diff**2)<.01*full_mse
                assert abs(carry_mse/full_mse-1)<.02
            assert np.isfinite(pred[:,j]).all()
            errors=(pred[:,j]-oracle[:,None])**2
            for k,condition in enumerate(conditions):
                delta=errors[:,k]-errors[:,0]
                rows.append(dict(window=window,split=split,condition=condition['name'],mse=float(errors[:,k].mean()),mse_ratio_to_carry=float(errors[:,k].mean()/errors[:,0].mean()),error_minus_carry=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(n))))
            state.update(completed_windows=j+1,rows=rows,split_controls=split_checks,zero_all_checks=zero_checks,selective_checks_passed=True)
            np.savez_compressed(output/'position_predictions.npz',prediction=pred,uninterrupted=uninterrupted,windows=windows,conditions=[c['name'] for c in conditions])
            save(output/'position_metrics.json',rows);save(output/'manifest.json',state);persist()
            emit('reset_position_completed',run_name=output.name,window=window,mse=errors.mean(0).tolist(),elapsed_seconds=time.monotonic()-started)
        state['parameter_sha256_after']=digest_model(model);assert state['parameter_sha256_after']==before
        state.update(status='finished',rows=rows);return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800]);raise
    finally:
        state['elapsed_seconds']=time.monotonic()-started;save(output/'manifest.json',state);persist()
