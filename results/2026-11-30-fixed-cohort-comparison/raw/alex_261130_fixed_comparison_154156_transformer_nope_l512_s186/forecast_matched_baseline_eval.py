"""Frozen baseline evaluation on the component adaptation test cohort."""
import hashlib
import importlib.metadata
import time
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_component_adapt import prepare_data, digest_parameters
from forecast_fixed512_train import save, emit, tokens_at


@torch.no_grad()
def run(config, output, persist=lambda:None):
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
    try:
        ev=config['adapt_eval'];hs=ev['histories'];n=ev['test_series']
        data=prepare_data(ev['test_seed'],n,hs,config['data'])
        if 'comparison_protocol' in config:
            protocol=config['comparison_protocol']
            assert ev['test_seed']==protocol['series_seed'] and n==protocol['series_count']
            assert hs==protocol['histories'] and config['data']==protocol['data']
            arrays={k:data[k] for k in ['theta','query','oracle','bayes']}
            arrays['histories']=np.asarray(hs,dtype=np.int64)
            verified={}
            for key,value in arrays.items():
                digest=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                assert digest==protocol['reference_array_sha256'][key],key
                verified[key]=digest
            state['comparison_protocol_verified']=verified
            state['complete_stream_sha256']=hashlib.sha256(memoryview(data['values']).cast('B')).hexdigest()
        np.savez_compressed(output/'test_reference.npz',theta=data['theta'],query=data['query'],bayes=data['bayes'],oracle=data['oracle'],histories=hs)
        state['test_cohort_sha256']=data['cohort_sha256'];state['status']='evaluating'
        prediction=np.full((n,len(hs)),np.nan)
        batch=ev['batch_size'];chunk=ev['chunk_length']
        for i in range(0,n,batch):
            if time.monotonic()>deadline:raise TimeoutError('Approved evaluation worker limit approached')
            end=min(n,i+batch);cache=None;last=0
            for j,t in enumerate(hs):
                while last<t:
                    stop=min(t,last+chunk)
                    pred,cache=model(tokens_at(data['values'][i:end],last,stop,'cuda'),states=cache,return_state=True)
                    last=stop
                prediction[i:end,j]=pred[:,-1].double().cpu().numpy()
            del cache,pred
            state['completed_series']=end
            if i==0 or end%32==0 or end==n:
                assert np.isfinite(prediction[:end]).all()
                np.savez_compressed(output/'test_predictions.npz',prediction=prediction,completed_series=end)
                state['elapsed_seconds']=time.monotonic()-start
                save(output/'manifest.json',state);persist()
                emit('baseline_eval_progress',run_name=output.name,series=end,total=n,seconds=state['elapsed_seconds'])
        state['test']=[dict(history=h,oracle_mse=float(np.mean((prediction[:,j]-data['oracle'][:,j])**2)),
            bayes_distance=float(np.mean((prediction[:,j]-data['bayes'][:,j])**2))) for j,h in enumerate(hs)]
        state['model_sha256_after']=digest_parameters(model,names)
        assert state['model_sha256_after']==before
        state['status']='finished'
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:2000]);raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start
        save(output/'manifest.json',state);persist()
