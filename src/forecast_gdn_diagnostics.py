"""Read-only GDN gate profiles and fixed-query history replay; no parameter edits."""
import hashlib,inspect,time
from pathlib import Path
import numpy as np
import torch
from forecast_data import sample_streams,posterior_moments
from forecast_reference import ReferenceForecaster
from forecast_fixed512_train import save,emit,tokens_at
from forecast_replay_reference import suffix_bayes

class GateRecorder:
    def __init__(self,model,series,edges):
        self.edges=edges;self.start=None;self.handles=[]
        shape=(series,model.config['layers'],model.config['heads'],len(edges)-1)
        self.stats={k:np.full(shape,np.nan) for k in ['neg_log_alpha','alpha','beta','beta_square','beta_low','beta_high']}
        for layer,block in enumerate(model.backbone.layers):
            attn=block.attn
            assert not attn.allow_neg_eigval
            self.handles.append(attn.a_proj.register_forward_hook(self.hook(layer,attn,'alpha')))
            self.handles.append(attn.b_proj.register_forward_hook(self.hook(layer,attn,'beta')))
    def hook(self,layer,attn,kind):
        def record(module,args,raw):
            if self.start is None:return
            assert raw.ndim==3 and raw.shape[1]==self.edges[-1]
            from fla.ops.gated_delta_rule.gate import naive_gdn_gate
            from fla.ops.common.gate import fused_beta_sigmoid
            with torch.autocast('cuda',enabled=False):
                if kind=='alpha':
                    loga=naive_gdn_gate(raw.detach(),attn.A_log,attn.dt_bias)
                    values={'neg_log_alpha':-loga,'alpha':loga.exp()}
                else:
                    beta=fused_beta_sigmoid(raw.detach())
                    values={'beta':beta,'beta_square':beta.square(),'beta_low':(beta<.1).float(),'beta_high':(beta>.9).float()}
                for key,value in values.items():
                    means=torch.stack([value[:,a:b].mean(1) for a,b in zip(self.edges[:-1],self.edges[1:])],-1).float().cpu().numpy()
                    self.stats[key][self.start:self.start+len(raw),layer]=means
        return record
    def close(self):
        for h in self.handles:h.remove()

@torch.no_grad()
def run(config,output,persist=lambda:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+config['diagnostics']['soft_limit_seconds']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    checkpoint=Path(config['checkpoint_path']);digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest();assert digest==config['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['completed_steps']==2500 and saved['config']['model']==config['model'] and saved['config']['training']==config['training']
    model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(saved['model']);del saved
    model.eval();model.requires_grad_(False)
    def parameter_digest():
        h=hashlib.sha256()
        for name,p in model.state_dict().items():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=parameter_digest()
    state=dict(status='running',run_name=output.name,config=config,checkpoint_sha256=digest,parameter_sha256_before=before,model=model.description())
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    import fla.layers.gated_deltanet as layer_impl
    import fla.ops.gated_delta_rule.gate as gate_impl
    import fla.ops.common.gate as beta_impl
    for name,module in [('fla_layer_source.py',layer_impl),('fla_gate_source.py',gate_impl),('fla_beta_source.py',beta_impl)]:
        (output/name).write_text(inspect.getsource(module))
    save(output/'manifest.json',state);persist()
    recorder=None
    try:
        ev=config['diagnostics'];end=ev['query'];n=ev['series'];windows=ev['windows'];batch=ev['batch_size'];d=config['data']
        data=sample_streams(ev['seed'],n,end,d['bound'],d['noise_std']);values=data['values'];theta=data['theta'];oracle=theta*values[:,end]
        # Recover the exact original query and coefficient cohort before comparing checkpoints.
        with np.load(checkpoint.parent/'reference.npz') as z:np.testing.assert_array_equal(theta,z['theta'])
        np.savez_compressed(output/'reference.npz',theta=theta,oracle=oracle,query_value=values[:,end],query=end,windows=windows)
        predictions=np.full((n,len(windows)),np.nan)
        edges=[0,64,128,256,512,1024,2048,4096,8192,16384,32768,65536]
        recorder=GateRecorder(model,ev['profile_series'],edges)
        # A genuine no-op instrumentation check on the same batch, before collecting profiles.
        x=tokens_at(values[:batch],0,end,'cuda');plain=model(x)[:,-1].float().cpu().numpy()
        recorder.start=0;observed=model(x)[:,-1].float().cpu().numpy();recorder.start=None
        np.testing.assert_array_equal(plain,observed)
        state['instrumentation_max_abs_difference']=float(np.max(np.abs(plain-observed)))
        del x
        gate_parameters=[]
        for l,block in enumerate(model.backbone.layers):
            a=block.attn
            gate_parameters.append(dict(layer=l+1,A_log=a.A_log.float().cpu().tolist(),dt_bias=a.dt_bias.float().cpu().tolist(),a_projection_row_norms=a.a_proj.weight.float().norm(dim=1).cpu().tolist(),b_projection_row_norms=a.b_proj.weight.float().norm(dim=1).cpu().tolist()))
        save(output/'gate_parameters.json',gate_parameters)
        for j in reversed(range(len(windows))):
            window=windows[j]
            for i in range(0,n,batch):
                if time.monotonic()>deadline:raise TimeoutError('Diagnostic time budget exceeded')
                stop=min(n,i+batch)
                recorder.start=i if window==end and i<ev['profile_series'] else None
                pred=model(tokens_at(values[i:stop],end-window,end,'cuda'))[:,-1].double().cpu().numpy();recorder.start=None
                predictions[i:stop,j]=pred
            assert np.isfinite(predictions[:,j]).all()
            np.savez_compressed(output/'replay_predictions.npz',prediction=predictions,windows=windows,query=end)
            if window==end:
                for a in recorder.stats.values():assert np.isfinite(a).all()
                np.savez_compressed(output/'gate_profiles.npz',**recorder.stats,bin_edges=edges,theta=theta[:ev['profile_series']])
            error=(predictions[:,j]-oracle)**2
            emit('replay_progress',run_name=output.name,window=window,mse=float(error.mean()))
            save(output/'manifest.json',state);persist()
        recorder.close();recorder=None
        # Exact suffix posterior includes information in the first visible observation.
        bayes=np.empty_like(predictions);quadrature=[]
        for j,window in enumerate(windows):
            b=suffix_bayes(values,end,window,d['bound'],d['noise_std'],nodes=256)
            coarse=suffix_bayes(values,end,window,d['bound'],d['noise_std'],nodes=128)
            diff=float(np.max(np.abs(b-coarse)));assert diff<1e-7
            bayes[:,j]=b;quadrature.append(diff)
        np.savez_compressed(output/'reference.npz',theta=theta,oracle=oracle,query_value=values[:,end],query=end,windows=windows,bayes_mean=bayes)
        rows=[];full_errors=(predictions[:,-1]-oracle)**2
        for j,window in enumerate(windows):
            errors=(predictions[:,j]-oracle)**2;delta=errors-full_errors
            rows.append(dict(window=window,mse=float(errors.mean()),mse_series_se=float(errors.std(ddof=1)/np.sqrt(n)),
                change_from_full_mse=float(((predictions[:,j]-predictions[:,-1])**2).mean()),
                error_minus_full=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(n)),
                bayes_mse=float(((bayes[:,j]-oracle)**2).mean())))
        save(output/'replay_metrics.json',rows)
        state.update(parameter_sha256_after=parameter_digest(),quadrature_max_abs=max(quadrature))
        assert state['parameter_sha256_after']==before
        # Frozen-checkpoint full/window endpoints must reproduce the earlier evaluation.
        prior=Path(config['endpoint_reference_path'])
        with np.load(prior) as z:
            j=list(z['origins']).index(end)
            maxdiff=float(np.max(np.abs(np.stack([predictions[:,-1],predictions[:,0]],-1)-z['prediction'][:,j])))
        state['previous_endpoint_max_abs_difference']=maxdiff
        if maxdiff>1e-6:raise AssertionError(f'Unexpected mismatch with original predictions: {maxdiff}')
        state.update(status='finished',rows=rows)
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800]);raise
    finally:
        if recorder is not None:recorder.close()
        state['elapsed_seconds']=time.monotonic()-start;save(output/'manifest.json',state);persist()
