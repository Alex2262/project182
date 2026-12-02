"""Bounded, matched hardware pilot. Frozen weights; no training or custom kernels."""
import gc
import hashlib
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import torch

from forecast_eval_stream import predict_batch, transition_tokens
from forecast_fixed512_train import save, emit, tokens_at
from forecast_matched_baseline_eval import prepare_cohort
from forecast_reference import ReferenceForecaster
from forecast_component_adapt import digest_parameters


def input_sensitivities(model, values):
    raw = values.detach().clone().requires_grad_(True)
    prediction = model(transition_tokens(raw, 0, raw.shape[1] - 1))[:, -1]
    gradient, = torch.autograd.grad(prediction.sum(), raw)
    return prediction.detach(), gradient.detach()


def run(plan, gpu_request, output, persist=lambda: None, started=None):
    start = time.monotonic() if started is None else started
    deadline = start + 840
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(185)
    state = dict(status='starting', gpu_requested=gpu_request, gpu_actual=torch.cuda.get_device_name(),
                 plan=plan, records=[], files=[], selected_forward={}, selected_gradient={},
                 versions={k: importlib.metadata.version(k) for k in ['torch','transformers','fla-core','triton','numpy']})
    last_commit = 0

    def write(force=False):
        nonlocal last_commit
        state['elapsed_seconds'] = time.monotonic() - start
        save(output/'manifest.json', state)
        if force or time.monotonic()-last_commit >= 60:
            t = time.monotonic(); persist()
            state['persist_seconds'] = state.get('persist_seconds', 0) + time.monotonic()-t
            last_commit = time.monotonic()

    def check(new_case=False):
        if time.monotonic() > (start+780 if new_case else deadline):
            raise TimeoutError('Approved pilot soft stopping limit')

    def record(row):
        state['records'].append(row)
        emit('gpu_pilot_progress',gpu=gpu_request,**row)
        write()

    def artifact(name, **arrays):
        np.savez_compressed(output/name, **arrays)
        state['files'].append(name)

    def measure(fn):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.monotonic(); result = fn(); torch.cuda.synchronize()
        metrics = dict(seconds=time.monotonic()-t,
                       allocated_bytes=torch.cuda.max_memory_allocated(),
                       reserved_bytes=torch.cuda.max_memory_reserved())
        return result, metrics

    def load(cp):
        check()
        t = time.monotonic()
        path = Path(cp['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == cp['sha256']
        old = torch.load(path, map_location='cpu', weights_only=False)
        assert old['completed_steps'] == 2500
        cfg = old['config']['model']
        assert cfg['family'] == cp['family'] and cfg['layers'] == 4 and cfg['width'] == 256
        assert old['config']['training']['seed'] == cp['seed']
        assert old['config']['training']['lengths'] == [cp['training_history']]
        model = ReferenceForecaster(cfg).cuda().float()
        model.load_state_dict(old['model']); del old
        model.eval(); model.requires_grad_(False)
        record(dict(phase='load',model=label(cp),seconds=time.monotonic()-t,
                    parameter_sha256=digest_parameters(model,{n for n,_ in model.named_parameters()})))
        return model

    def label(cp):
        return f"{cp['family']}_{cp['training_history']}"

    def forward(model, values, histories, batch, chunk):
        return torch.cat([predict_batch(model,values[i:i+batch],histories,chunk,deadline)
                          for i in range(0,len(values),batch)])

    def gradients(model, values, batch):
        ps=[]; gs=[]
        for i in range(0,len(values),batch):
            check()
            p,g=input_sensitivities(model,values[i:i+batch]); ps.append(p); gs.append(g)
        return torch.cat(ps), torch.cat(gs)

    write(True)
    try:
        for name in plan['source_sha256']:
            raw=Path(__file__).with_name(name).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==plan['source_sha256'][name]
            (output/name).write_bytes(raw)
        protocol=plan['comparison_protocol']; hs=protocol['histories']
        config=dict(adapt_eval=dict(test_seed=protocol['series_seed'],test_series=protocol['series_count'],histories=hs),
                    data=protocol['data'],comparison_protocol=protocol)
        t=time.monotonic(); prepared=prepare_cohort(config); torch.cuda.synchronize()
        state['preparation_seconds']=time.monotonic()-t
        state['verified_reference_hashes']=prepared['verified'];state['complete_stream_sha256']=prepared['stream_hash']
        values=prepared['values'];data=prepared['data']
        artifact('reference.npz',histories=hs,series_ids=np.arange(128),theta=data['theta'][:128],
                 oracle=data['oracle'][:128],bayes=data['bayes'][:128],query=data['query'][:128],
                 sensitivity_observations=values[:16,:16385].cpu().numpy())
        cp_by_label={label(cp):cp for cp in plan['checkpoints']}
        # Compare both architectures first, then use the selected batches for the 4k GDN.
        order=['gated_deltanet_512','transformer_nope_512','gated_deltanet_4096']
        for key in order:
            check();cp=cp_by_label[key];model=load(cp);family=cp['family']
            settings=plan['forward_batching'][family];chunk=settings['chunk_length']
            if key in plan['forward_batching']['checkpoints']:
                check(True)
                # The original loop, at the same batch/chunk, checks the host/device rewrite.
                raw=values[:4].cpu().numpy();cache=None;last=0;old_predictions=[]
                with torch.no_grad():
                    for t in hs:
                        while last<t:
                            stop=min(t,last+chunk)
                            pred,cache=model(tokens_at(raw,last,stop,'cuda'),states=cache,return_state=True);last=stop
                        old_predictions.append(pred[:,-1].double().cpu().numpy())
                del cache,pred
                new=forward(model,values[:4],hs,4,chunk).double().cpu().numpy()
                old_predictions=np.stack(old_predictions,1)
                assert np.allclose(new,old_predictions,atol=1e-6,rtol=1e-5),'Legacy prediction mismatch'
                record(dict(phase='legacy_check',model=key,max_abs=float(np.max(np.abs(new-old_predictions))),passed=True))
                reference=None; candidates=[]
                for batch in settings['batch_sizes']:
                    check(True)
                    try:
                        result,warm=measure(lambda:forward(model,values[:32],hs,batch,chunk))
                        current=result.double().cpu().numpy();del result
                        if reference is None:reference=current.copy()
                        rmse=float(np.sqrt(np.mean((reference-data['oracle'][:32])**2)))
                        diff=float(np.sqrt(np.mean((current-reference)**2)))
                        passed=bool(diff<=0.01*rmse)
                        trials=[]
                        for repeat in range(2):
                            check()
                            result,metrics=measure(lambda:forward(model,values[:32],hs,batch,chunk));del result
                            trials.append(metrics)
                        row=dict(phase='forward_benchmark',model=key,batch=batch,series=32,warmup=warm,trials=trials,
                                 seconds_per_series=float(np.median([r['seconds'] for r in trials])/32),
                                 max_abs=float(np.max(np.abs(current-reference))),rms_difference=diff,
                                 oracle_mse=float(np.mean((current-data['oracle'][:32])**2)),passed=passed)
                        record(row)
                        if passed:candidates.append(row)
                    except torch.cuda.OutOfMemoryError:
                        record(dict(phase='forward_benchmark',model=key,batch=batch,status='oom'))
                        gc.collect();torch.cuda.empty_cache();break
                if not candidates:raise RuntimeError('No numerically valid forward batch')
                best=min(r['seconds_per_series'] for r in candidates)
                state['selected_forward'][family]=min(r['batch'] for r in candidates if r['seconds_per_series']<=best*1.05)
            batch=state['selected_forward'][family]
            result,metrics=measure(lambda:forward(model,values[:128],hs,batch,chunk))
            pred=result.double().cpu().numpy();del result
            artifact(f'{key}_forward.npz',prediction=pred,histories=hs,series_ids=np.arange(128))
            record(dict(phase='useful_forward',model=key,batch=batch,series=128,**metrics,
                        oracle_mse=np.mean((pred-data['oracle'][:128])**2,axis=0).tolist()))
            del model;gc.collect();torch.cuda.empty_cache()
        # FP32 input derivatives are a different workload and use independent batch tuning.
        for key in order:
            check();cp=cp_by_label[key];model=load(cp);family=cp['family']
            model.config['precision']='float32'
            state['attention_implementation']=getattr(model.backbone.config,'_attn_implementation',None)
            if key in plan['sensitivity_pilot']['batching_check']['checkpoints']:
                reference=None;candidates=[]
                for batch in [1,2,4]:
                    check(True)
                    try:
                        result,warm=measure(lambda:gradients(model,values[:4,:16385],batch))
                        current=result[1].double().cpu().numpy();del result
                        if reference is None:reference=current.copy()
                        rel=float(np.linalg.norm(current-reference)/max(np.linalg.norm(reference),1e-30))
                        result,metrics=measure(lambda:gradients(model,values[:4,:16385],batch));del result
                        row=dict(phase='gradient_benchmark',model=key,batch=batch,series=4,history=16384,
                                 warmup=warm,**metrics,seconds_per_series=metrics['seconds']/4,
                                 relative_l2=rel,max_abs=float(np.max(np.abs(current-reference))),passed=rel<=1e-3)
                        record(row)
                        if row['passed']:candidates.append(row)
                    except torch.cuda.OutOfMemoryError:
                        record(dict(phase='gradient_benchmark',model=key,batch=batch,status='oom'))
                        gc.collect();torch.cuda.empty_cache();break
                if candidates:
                    best=min(r['seconds_per_series'] for r in candidates)
                    state['selected_gradient'][family]=min(r['batch'] for r in candidates if r['seconds_per_series']<=best*1.05)
                else:state['selected_gradient'][family]=None
            batch=state['selected_gradient'].get(family)
            if batch is not None:
                for h in [2048,8192,16384]:
                    check()
                    try:
                        result,metrics=measure(lambda:gradients(model,values[:16,:h+1],batch))
                        pred=result[0].double().cpu().numpy();grad=result[1].cpu().numpy();del result
                        artifact(f'{key}_sensitivity_{h}.npz',prediction=pred,gradient=grad,history=h,series_ids=np.arange(16))
                        record(dict(phase='useful_gradient',model=key,history=h,batch=batch,series=16,**metrics))
                    except torch.cuda.OutOfMemoryError:
                        record(dict(phase='useful_gradient',model=key,history=h,batch=batch,status='oom'))
                        gc.collect();torch.cuda.empty_cache();break
            after=digest_parameters(model,{n for n,_ in model.named_parameters()})
            before=[r['parameter_sha256'] for r in state['records'] if r['phase']=='load' and r['model']==key][-1]
            assert after==before,'Frozen weights changed'
            del model;gc.collect();torch.cuda.empty_cache()
        state['status']='finished'
    except TimeoutError as exc:
        state.update(status='partial_time_limit',error=str(exc))
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write(True)
    return state
