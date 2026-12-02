"""Frozen baseline evaluation on the component adaptation test cohort."""
import hashlib
import importlib.metadata
import time
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_component_adapt import prepare_data, digest_parameters
from forecast_fixed512_train import save, emit
from forecast_eval_stream import predict_batch


def cohort_key(config):
    import json
    ev = config['adapt_eval']
    return json.dumps([ev['test_seed'], ev['test_series'], ev['histories'],
                       config['data'], config.get('comparison_protocol')], sort_keys=True)


def prepare_cohort(config, device='cuda'):
    """Generate the full canonical cohort once, before any optional subsetting."""
    ev = config['adapt_eval']; hs = ev['histories']; n = ev['test_series']
    data = prepare_data(ev['test_seed'], n, hs, config['data'])
    verified = {}
    if 'comparison_protocol' in config:
        protocol = config['comparison_protocol']
        assert ev['test_seed'] == protocol['series_seed'] and n == protocol['series_count']
        assert hs == protocol['histories'] and config['data'] == protocol['data']
        arrays = {k: data[k] for k in ['theta', 'query', 'oracle', 'bayes']}
        arrays['histories'] = np.asarray(hs, dtype=np.int64)
        for key, value in arrays.items():
            digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            assert digest == protocol['reference_array_sha256'][key], key
            verified[key] = digest
    stream_hash = hashlib.sha256(memoryview(data['values']).cast('B')).hexdigest()
    # Cast once on the host, then copy once. This matches the old per-token cast.
    values = torch.from_numpy(data.pop('values').astype(np.float32)).to(device)
    return dict(key=cohort_key(config), data=data, values=values,
                verified=verified, stream_hash=stream_hash)


def run_group(configs, output_root, persist=lambda: None):
    """Sequential checkpoints in one warm process; no concurrent model state."""
    if not configs:
        raise ValueError('Empty checkpoint group')
    key = cohort_key(configs[0])
    if any(cohort_key(c) != key for c in configs):
        raise ValueError('Grouped checkpoints must use the identical cohort and protocol')
    prepared = prepare_cohort(configs[0])
    return [run(c, Path(output_root) / c['run_name'], persist, prepared=prepared) for c in configs]


@torch.no_grad()
def run(config, output, persist=lambda:None, *, prepared=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+config['modal']['work_soft_limit_seconds']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    torch.manual_seed(config['training']['seed'])
    parent=Path(config['checkpoint_path'])
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==config['checkpoint_sha256']
    old=torch.load(parent,map_location='cpu',weights_only=False)
    assert old['completed_steps']==2500 and old['config']['model']==config['model']
    model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(old['model']);del old
    model.eval();model.requires_grad_(False)
    names={n for n,_ in model.named_parameters()};before=digest_parameters(model,names)
    state=dict(status='starting',run_name=output.name,config=config,completed_steps=0,completed_series=0,
        model_sha256_before=before,gpu=torch.cuda.get_device_name(),
        versions={k:importlib.metadata.version(k) for k in ['torch','transformers','fla-core','triton']})
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'manifest.json',state);persist()
    prediction_device=None
    def snapshot():
        if prediction_device is not None:
            prediction=prediction_device.double().cpu().numpy()
            assert np.isfinite(prediction[:state['completed_series']]).all()
            np.savez_compressed(output/'test_predictions.npz',prediction=prediction,
                                completed_series=state['completed_series'])
        state['elapsed_seconds']=time.monotonic()-start
        save(output/'manifest.json',state);persist()
    try:
        ev=config['adapt_eval'];hs=ev['histories'];n=ev['test_series']
        if prepared is None:prepared=prepare_cohort(config)
        assert prepared['key']==cohort_key(config)
        data=prepared['data'];values=prepared['values']
        state['comparison_protocol_verified']=prepared['verified']
        state['complete_stream_sha256']=prepared['stream_hash']
        np.savez_compressed(output/'test_reference.npz',theta=data['theta'],query=data['query'],bayes=data['bayes'],oracle=data['oracle'],histories=hs)
        state['test_cohort_sha256']=data['cohort_sha256'];state['status']='evaluating'
        prediction_device=torch.full((n,len(hs)),float('nan'),device=values.device,dtype=torch.float32)
        batch=ev['batch_size'];chunk=ev['chunk_length']
        save_series=ev.get('save_every_series',256);save_seconds=ev.get('save_every_seconds',60)
        assert batch>0 and save_series>0 and save_seconds>0
        last_save=time.monotonic();saved_series=0;last_log=last_save
        for i in range(0,n,batch):
            if time.monotonic()>deadline:raise TimeoutError('Approved evaluation worker limit approached')
            end=min(n,i+batch)
            prediction_device[i:end]=predict_batch(model,values[i:end],hs,chunk,deadline)
            state['completed_series']=end
            now=time.monotonic()
            if end<n and (end-saved_series>=save_series or now-last_save>=save_seconds):
                snapshot();saved_series=end;last_save=time.monotonic()
            if i==0 or end==n or now-last_log>=15:
                emit('baseline_eval_progress',run_name=output.name,series=end,total=n,seconds=now-start)
                last_log=now
        prediction=prediction_device.double().cpu().numpy()
        assert np.isfinite(prediction).all()
        state['test']=[dict(history=h,oracle_mse=float(np.mean((prediction[:,j]-data['oracle'][:,j])**2)),
            bayes_distance=float(np.mean((prediction[:,j]-data['bayes'][:,j])**2))) for j,h in enumerate(hs)]
        state['model_sha256_after']=digest_parameters(model,names)
        assert state['model_sha256_after']==before
        state['status']='finished'
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:2000]);raise
    finally:
        snapshot()
