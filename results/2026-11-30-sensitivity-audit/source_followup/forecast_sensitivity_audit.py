"""Forward-only finite-response audit on frozen checkpoints and paired inputs."""
import gc, hashlib, json, time, tarfile
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_eval_stream import predict_batch
from forecast_matched_baseline_eval import prepare_cohort
from forecast_fixed512_train import save, emit
from forecast_component_adapt import digest_parameters

@torch.no_grad()
def run(plan, output, persist=lambda:None):
    start=time.monotonic();deadline=start+plan['resources']['soft_stop_seconds']
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    inputs=Path('/root/audit_inputs');prep=json.loads((inputs/'perturbation_plan.json').read_text())
    state=dict(status='starting',plan=plan,gpu=torch.cuda.get_device_name(),completed=[],case_progress=0)
    def write():
        state['elapsed_seconds']=time.monotonic()-start;save(out/'manifest.json',state);persist()
    write()
    try:
        if plan.get('compiler_cache'):
            cache=plan['compiler_cache'];archive=Path(cache['path'])
            assert hashlib.sha256(archive.read_bytes()).hexdigest()==cache['sha256']
            with tarfile.open(archive,'r:gz') as tf:tf.extractall('/tmp',filter='data')
            state['restored_compiler_cache_sha256']=cache['sha256']

        for name,sha in plan['source_sha256'].items():
            assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==sha,name
        for name,sha in plan['input_sha256'].items():
            assert hashlib.sha256((inputs/name).read_bytes()).hexdigest()==sha,name
        protocol=plan['comparison_protocol']
        config=dict(adapt_eval=dict(test_seed=protocol['series_seed'],test_series=protocol['series_count'],histories=protocol['histories']),data=protocol['data'],comparison_protocol=protocol)
        prepared=prepare_cohort(config,device='cpu')
        assert prepared['stream_hash']==plan['complete_stream_sha256']
        base_np=np.load(inputs/'perturbations/base.npz')['values']
        np.testing.assert_array_equal(prepared['values'][:128,:16385].numpy(),base_np)
        state['canonical_stream_verified']=prepared['stream_hash'];del prepared
        base=torch.from_numpy(base_np).cuda();cases=prep['cases'];directions={}
        for c in cases:
            name=c['direction_file']
            if name not in directions:
                with np.load(inputs/'perturbations'/name) as d:directions[name]={k:torch.from_numpy(d[k]).cuda() for k in d.files}
        all_predictions={};histories=[2048,8192,16384]
        for cp in plan['checkpoints']:
            if time.monotonic()>deadline:raise TimeoutError('Approved audit worker limit approached')
            model_start=time.monotonic();label=cp['label'];state['active']=label;state['case_progress']=0;write()
            path=Path(cp['path']);raw_hash=hashlib.sha256(path.read_bytes()).hexdigest()
            if cp.get('sha256'):assert raw_hash==cp['sha256']
            old=torch.load(path,map_location='cpu',weights_only=False)
            assert old['completed_steps']==cp['completed_steps']
            assert old['config']['model']==cp['model']
            assert old['config']['training']['seed']==cp['seed']
            if cp['condition'] in ('full','detach','reset'):assert old['config']['arm']==cp['condition']
            model=ReferenceForecaster(cp['model']).cuda().float();model.load_state_dict(old['model']);del old
            model.eval();model.requires_grad_(False)
            names={n for n,_ in model.named_parameters()};before=digest_parameters(model,names)
            family=cp['model']['family'];batch=32 if family=='gated_deltanet' else 16;chunk=4096 if family=='gated_deltanet' else 2048
            def forward(v,t):
                nested=[h for h in protocol['histories'] if h<=t]
                return torch.cat([predict_batch(model,v[i:i+batch],nested,chunk,deadline)[:,-1] for i in range(0,len(v),batch)]).cpu().numpy()
            bp=np.stack([forward(base[:,:t+1],t) for t in histories],1)
            prediction=np.full((len(cases),len(base)),np.nan,dtype=np.float32)
            for j,c in enumerate(cases):
                t=c['history'];d=directions[c['direction_file']];idx=d['indices'];v=base[:,:t+1].clone()
                # FP32 addition matches CPU preparation, without fused multiply-add.
                delta=d[c['direction']]*np.float32(c['sign']*c['epsilon'])
                v[:,idx]=v[:,idx]+delta
                prediction[j]=forward(v,t);del v,delta
                state['case_progress']=j+1
                if (j+1)%12==0:
                    np.savez_compressed(out/f'{label}.npz',base=bp,prediction=prediction,histories=histories,series_ids=np.arange(128))
                    emit('sensitivity_progress',checkpoint=label,cases=j+1,total=len(cases),elapsed_seconds=time.monotonic()-start);write()
            # Repeat unperturbed prediction to expose nondeterminism without new fitting.
            repeated=forward(base,16384)
            assert np.isfinite(prediction).all()
            after=digest_parameters(model,names);assert before==after
            np.savez_compressed(out/f'{label}.npz',base=bp,prediction=prediction,histories=histories,series_ids=np.arange(128),repeat_base_16k=repeated)
            state['completed'].append(dict(label=label,condition=cp['condition'],seed=cp['seed'],seconds=time.monotonic()-model_start,checkpoint_sha256=raw_hash,parameter_sha256=before,repeat_max_abs=float(np.max(np.abs(repeated-bp[:,-1])))))
            emit('sensitivity_checkpoint_complete',**state['completed'][-1]);write()
            del model;gc.collect();torch.cuda.empty_cache()
        state['status']='finished';write();return state
    except Exception as e:
        state['status']='stopped';state['error']=repr(e);write();raise
