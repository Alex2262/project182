"""One bounded, separately approved correctness/throughput check; no training launch."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import hashlib,json,os,time
import modal

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py',
           'forecast_fixed512_train.py','forecast_component_adapt.py',
           'forecast_history_gradient.py','forecast_history_gradient_fast.py']
def personal():
    from modal import config
    assert os.environ.get('MODAL_PROFILE') == config._profile == 'alexander-tian'
    assert not any(os.environ.get(k) for k in ['MODAL_TOKEN_ID','MODAL_TOKEN_SECRET',
        'MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID','MODAL_OAUTH_CLIENT_SECRET',
        'MODAL_OAUTH_JWT_KEY','MODAL_CONFIG_PATH','MODAL_SERVER_URL'])
if modal.is_local(): personal()
# Keep this entrypoint self-contained: Modal uploads this module, not sibling
# launchers imported from the local scripts directory.
image = (modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.10.0',index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('transformers==5.6.2','flash-linear-attention==0.6.0','fla-core==0.6.0',
                 'numpy==2.2.6','scipy==1.16.3','PyYAML==6.0.3')
    .pip_install('triton==3.7.1').pip_install('wandb==0.31.1')
    .env({'PYTHONPATH':'/root/project/src','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4',
          'TOKENIZERS_PARALLELISM':'false','FLA_CONV_BACKEND':'triton','HF_HUB_OFFLINE':'1',
          'HF_HUB_DISABLE_TELEMETRY':'1','TRITON_CACHE_DIR':'/tmp/reference-benchmark-triton',
          'TRITON_F32_DEFAULT':'ieee'}))
for name in SOURCES:
    image = image.add_local_file(ROOT/'src'/name,remote_path='/root/project/src/'+name)
volume = modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
app = modal.App('project182-history-gradient-benchmark')

def plan():
    p=json.loads((ROOT/'outputs/history_gradient/revised_plan.json').read_text())
    c=next(c for c in p['configs'] if c['arm']=='full' and c['training']['seed']==185)
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_history_gradient_bench_%H%M%S')
    return dict(run_name=stamp, parent_config=c, gpu='A100-80GB', cpu=4, memory_mib=24576,
                timeout_seconds=600, retries=0, benchmark_steps_per_arm=6,
                launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                optimizer_learning_rate=0, parameters_changed=False,
                timing_arms=['full','detach','reset'], evaluation_timing_series=128,
                source_sha256={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest()
                               for n in SOURCES})

@app.function(image=image,gpu='A100-80GB',cpu=4,memory=24576,timeout=600,retries=0,
              max_containers=1,scaledown_window=2,volumes={'/artifacts':volume})
def benchmark(c):
    import numpy as np,torch,tarfile
    from forecast_reference import ReferenceForecaster
    from forecast_history_gradient import forwards
    from forecast_history_gradient_fast import layerwise_training,backward_batch_fast
    from forecast_fixed512_train import tokens_at
    from forecast_fixed512_data import FixedTrainingStream
    from forecast_data import sample_streams
    from forecast_component_adapt import prepare_data,evaluate
    start=time.monotonic();volume.reload()
    out=Path('/artifacts/history_gradient_benchmarks')/c['run_name'];out.mkdir(parents=True,exist_ok=False)
    result=dict(status='loading',config=c,checks={},timings={})
    def save(stage):
        result['status']=stage;result['elapsed_seconds']=time.monotonic()-start
        (out/'benchmark.json').write_text(json.dumps(result,indent=2));volume.commit()
        print(json.dumps(dict(stage=stage,elapsed_seconds=result['elapsed_seconds'],checks=result['checks'],timings=result['timings'])),flush=True)
    try:
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
        for name,sha in c['source_sha256'].items():
            data=(Path('/root/project/src')/name).read_bytes();assert hashlib.sha256(data).hexdigest()==sha
            (out/name).write_bytes(data)
        archive=Path('/artifacts/reference_compiler_cache')/(torch.cuda.get_device_name().replace(' ','_')+'_triton371.tar.gz')
        if archive.exists():
            with tarfile.open(archive) as f:f.extractall('/tmp/reference-benchmark-triton',filter='data')
        pc=c['parent_config'];path=Path(pc['checkpoint_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pc['checkpoint_sha256']
        parent=torch.load(path,map_location='cpu',weights_only=False)
        model=ReferenceForecaster(pc['model']).cuda().float();model.load_state_dict(parent['model']);model.train()
        v=sample_streams(94090005,2,1024,.95,.5)['values'];x=tokens_at(v,0,1024,'cuda')
        target=torch.as_tensor(v[:,2:],device='cuda',dtype=torch.float32)
        model.config['precision']='float32'
        for arm in c['timing_arms']:
            save('checking_fp32_'+arm)
            model.zero_grad(set_to_none=True);old=forwards(model,x,arm)
            (old-target).square().mean().backward()
            old_grads={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            with layerwise_training(model,arm):new=model(x)
            (new-target).square().mean().backward()
            current={n:p.grad for n,p in model.named_parameters() if p.grad is not None}
            assert current.keys()==old_grads.keys()
            num=sum(float((current[n]-g).double().square().sum()) for n,g in old_grads.items())
            den=sum(float(g.double().square().sum()) for g in old_grads.values())
            check=dict(forward_max_abs=float((new.detach()-old.detach()).abs().max()),gradient_relative_error=(num/max(den,1e-30))**.5)
            result['checks'][arm]=check
            assert check['forward_max_abs']<1e-4 and check['gradient_relative_error']<1e-4,check
            del old,new,old_grads,current
        model.config['precision']='bfloat16'
        predictions={}
        for arm in c['timing_arms']:
            save('checking_bf16_'+arm)
            model.zero_grad(set_to_none=True);z=x.detach().clone().requires_grad_(True)
            with layerwise_training(model,arm):y=model(z)
            gradient=torch.autograd.grad(y[:,512:].square().mean(),z)[0]
            prefix=float(gradient[:,:512].abs().sum());suffix=float(gradient[:,512:].abs().sum())
            assert suffix>0 and ((prefix>0) if arm=='full' else (prefix==0))
            predictions[arm]=y.detach()
            with torch.no_grad():old=forwards(model,x,arm)
            relative=float(((old-y.detach()).square().sum()/old.square().sum()).sqrt())
            result['checks'][arm].update(prefix_gradient_l1=prefix,suffix_gradient_l1=suffix,bf16_forward_relative_error=relative)
            assert relative<.01
            del y,z,gradient,old
        assert torch.equal(predictions['full'],predictions['detach'])
        del predictions;model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        tr=pc['adaptation'];stream=FixedTrainingStream(tr['data_seed'],tr['length'],.95,.5)
        tick=time.monotonic();values=stream.batch(tr['batch_size'])['values']
        result['data_generation_seconds']=time.monotonic()-tick
        for arm in c['timing_arms']:
            save('timing_'+arm)
            opt=torch.optim.Adam(model.parameters(),lr=0.,betas=(.9,.999),eps=1e-8)
            timings=[]
            for step in range(c['benchmark_steps_per_arm']):
                torch.cuda.synchronize();tick=time.monotonic();opt.zero_grad(set_to_none=True)
                loss=backward_batch_fast(model,values,arm,tr)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                torch.cuda.synchronize();timings.append(time.monotonic()-tick)
            result['timings'][arm]=dict(step_seconds=timings,median_warm_step_seconds=float(np.median(timings[1:])),last_loss=loss)
            del opt
        for n,p in model.state_dict().items():assert torch.equal(p.cpu(),parent['model'][n]),n
        save('timing_evaluation');model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        tick=time.monotonic();data=prepare_data(93090001,128,[512,4096,16384,65536],pc['data'])
        evaluate(model,data,[512,4096,16384,65536],8,4096,start+570)
        eval_seconds=time.monotonic()-tick;result['evaluation_128_seconds']=eval_seconds
        worst=max(t['median_warm_step_seconds'] for t in result['timings'].values())
        result['estimated_full_run_seconds']=(worst+result['data_generation_seconds'])*1000+eval_seconds*42+180
        result['fits_with_5_minute_margin']=result['estimated_full_run_seconds']<2400
        save('finished')
    except Exception as e:
        result['error']=type(e).__name__+': '+str(e);save('failed');raise
    return result

@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal();c=json.loads(Path(plan_file).read_text()) if plan_file else plan()
    if action=='dry-run':print(json.dumps(c,indent=2));return
    assert action=='launch' and c['timeout_seconds']==600 and c['benchmark_steps_per_arm']==6
    assert c['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for n,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest()==sha
    out=ROOT/'outputs/history_gradient'/c['run_name'];out.mkdir(parents=True,exist_ok=False)
    (out/'resolved_plan.json').write_text(json.dumps(c,indent=2))
    call=benchmark.spawn(c);(out/'call.json').write_text(json.dumps(dict(call_id=call.object_id)))
    result=call.get();(out/'benchmark.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
