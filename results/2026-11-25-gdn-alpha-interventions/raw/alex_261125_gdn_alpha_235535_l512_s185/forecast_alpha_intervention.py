"""Frozen GDN layerwise alpha interventions; beta rule and weights remain unchanged."""
import hashlib, inspect, math, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from forecast_data import sample_streams, posterior_moments
from forecast_reference import ReferenceForecaster
from forecast_fixed512_train import save, emit, tokens_at

@contextmanager
def alpha_scale(model, layer, multiplier):
    # log(alpha) = -exp(A_log) * softplus(raw_a + dt_bias).
    # Adding log(c) to A_log implements alpha' = alpha**c.
    if layer == 0:
        assert multiplier == 1
        yield
        return
    parameter = model.backbone.layers[layer-1].attn.A_log
    original = parameter.detach().clone()
    try:
        parameter.copy_(original + math.log(multiplier))
        yield
    finally:
        parameter.copy_(original)


def digest_model(model, exclude=None):
    h=hashlib.sha256()
    for name,p in model.state_dict().items():
        if name==exclude: continue
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def run(config, output, persist=lambda:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    ev=config['intervention'];start=time.monotonic();deadline=start+ev['soft_limit_seconds']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    checkpoint=Path(config['checkpoint_path']);sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sha==config['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['completed_steps']==2500 and saved['config']['model']==config['model'] and saved['config']['training']==config['training']
    model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(saved['model']);del saved
    model.eval();model.requires_grad_(False);before=digest_model(model)
    state=dict(status='running',run_name=output.name,config=config,parameter_sha256_before=before,checkpoint_sha256=sha,
        beta_policy='No beta parameter or rule intervention; downstream beta activations can respond to changed hidden states.')
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    import fla.layers.gated_deltanet as layer_impl
    import fla.ops.gated_delta_rule.gate as gate_impl
    (output/'fla_layer_source.py').write_text(inspect.getsource(layer_impl));(output/'fla_gate_source.py').write_text(inspect.getsource(gate_impl))
    save(output/'manifest.json',state);persist()
    try:
        n=ev['series'];origins=ev['origins'];end=max(origins);batch=ev['batch_size'];d=config['data'];variants=ev['variants']
        data=sample_streams(ev['seed'],n,end,d['bound'],d['noise_std']);values=data['values'];theta=data['theta']
        with np.load(checkpoint.parent/'reference.npz') as z:np.testing.assert_array_equal(theta,z['theta'])
        oracle=theta[:,None]*values[:,origins];bayes=np.empty_like(oracle)
        for j,t in enumerate(origins):
            x,y=values[:,:t],values[:,1:t+1]
            mean,_=posterior_moments((x*x).sum(1),(x*y).sum(1),d['bound'],d['noise_std'])
            bayes[:,j]=mean*values[:,t]
        np.savez_compressed(output/'reference.npz',theta=theta,oracle=oracle,query_values=values[:,origins],origins=origins,bayes_mean=bayes)
        # Verify the actual gate transform and selected-layer beta invariance on identical inputs.
        from fla.ops.gated_delta_rule.gate import naive_gdn_gate
        check_tokens=tokens_at(values[:2],0,512,'cuda')
        def capture():
            records={};handles=[]
            def hook(layer,kind,attn):
                def record(module,args,raw):
                    records[layer,kind]=(naive_gdn_gate(raw,attn.A_log,attn.dt_bias) if kind=='loga' else raw).detach().clone()
                return record
            for l,block in enumerate(model.backbone.layers,1):
                a=block.attn
                handles += [a.a_proj.register_forward_hook(hook(l,'loga',a)),a.b_proj.register_forward_hook(hook(l,'raw_beta',a))]
            try:pred=model(check_tokens).detach().clone()
            finally:
                for h in handles:h.remove()
            return records,pred
        base_gates,base_prediction=capture();checks=[]
        for variant in variants[1:]:
            l,c=variant['layer'],variant['multiplier'];excluded=f'backbone.layers.{l-1}.attn.A_log';untouched=digest_model(model,excluded)
            with alpha_scale(model,l,c):
                assert digest_model(model,excluded)==untouched
                gates,_=capture()
                torch.testing.assert_close(gates[l,'loga'],base_gates[l,'loga']*c,rtol=2e-6,atol=1e-7)
                assert torch.equal(gates[l,'raw_beta'],base_gates[l,'raw_beta'])
                checks.append(dict(variant=variant['name'],max_gate_error=float((gates[l,'loga']-base_gates[l,'loga']*c).abs().max()),selected_layer_beta_exact=True,other_parameters_exact=True))
            assert digest_model(model)==before
        restored=model(check_tokens);assert torch.equal(restored,base_prediction)
        state['intervention_checks']=checks;state['restored_predictions_exact']=True
        del check_tokens,base_gates,base_prediction,restored,gates
        predictions=np.full((len(variants),n,len(origins)),np.nan)
        rows=[]
        for v,variant in enumerate(variants):
            with alpha_scale(model,variant['layer'],variant['multiplier']):
                for i in range(0,n,batch):
                    if time.monotonic()>deadline:raise TimeoutError('Approved evaluation time limit exceeded')
                    stop=min(n,i+batch)
                    # Separate fresh prefix forwards preserve the earlier evaluation protocol.
                    for j,t in enumerate(origins):
                        predictions[v,i:stop,j]=model(tokens_at(values[i:stop],0,t,'cuda'))[:,-1].double().cpu().numpy()
                    if i and i%(batch*16)==0:emit('alpha_batch_progress',run_name=output.name,variant=variant['name'],completed_series=stop)
            assert digest_model(model)==before
            assert np.isfinite(predictions[v]).all()
            errors=(predictions[v]-oracle)**2
            for j,t in enumerate(origins):
                base_errors=(predictions[0,:,j]-oracle[:,j])**2;delta=errors[:,j]-base_errors
                rows.append(dict(variant=variant['name'],layer=variant['layer'],multiplier=variant['multiplier'],origin=t,
                    mse=float(errors[:,j].mean()),error_minus_baseline=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(n))))
            state['completed_variants']=v+1;state['rows']=rows
            np.savez_compressed(output/'intervention_predictions.npz',prediction=predictions,origins=origins,variant_names=[r['name'] for r in variants])
            save(output/'intervention_metrics.json',rows);save(output/'manifest.json',state);persist()
            emit('alpha_variant_completed',run_name=output.name,variant=variant['name'],mse=errors.mean(0).tolist(),elapsed_seconds=time.monotonic()-start)
            if v==0:
                with np.load(config['endpoint_reference_path']) as z:
                    prior=z['prediction'][:,list(z['origins']).index(end),0]
                diff=float(np.max(np.abs(predictions[0,:,-1]-prior)));state['previous_endpoint_max_abs_difference']=diff
                assert diff<=1e-6, f'Baseline endpoint mismatch {diff}'
        state['parameter_sha256_after']=digest_model(model);assert state['parameter_sha256_after']==before
        state.update(status='finished',rows=rows);return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800]);raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start;save(output/'manifest.json',state);persist()
