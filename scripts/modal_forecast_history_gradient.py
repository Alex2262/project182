"""Nine approved matched forward-history/gradient-history ablations."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import copy,hashlib,json,os,time
import modal
ROOT=Path(__file__).resolve().parents[1]
PROFILE='alexander-tian'
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_component_adapt.py','forecast_history_gradient.py','forecast_history_gradient_fast.py']
def personal():
    from modal import config
    assert os.environ.get('MODAL_PROFILE')==config._profile==PROFILE
    assert not any(os.environ.get(k) for k in ['MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID','MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY','MODAL_CONFIG_PATH','MODAL_SERVER_URL'])
if modal.is_local():personal()
image=(modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.10.0',index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('transformers==5.6.2','flash-linear-attention==0.6.0','fla-core==0.6.0','numpy==2.2.6','scipy==1.16.3','PyYAML==6.0.3')
    .pip_install('triton==3.7.1').pip_install('wandb==0.31.1')
    .env({'PYTHONPATH':'/root/project/src','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','FLA_CONV_BACKEND':'triton','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TRITON_CACHE_DIR':'/tmp/reference-benchmark-triton','TRITON_F32_DEFAULT':'ieee'}))
for n in SOURCES:image=image.add_local_file(ROOT/'src'/n,remote_path='/root/project/src/'+n)
volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
app=modal.App('project182-history-gradient')
@app.function(image=image,gpu='A100-80GB',cpu=4,memory=24576,timeout=5400,retries=0,max_containers=9,scaledown_window=2,secrets=[modal.Secret.from_name('project182-wandb')],volumes={'/artifacts':volume})
def experiment(c):
    import torch,tarfile
    from forecast_history_gradient import run
    volume.reload()
    for n,sha in c['source_sha256'].items():assert hashlib.sha256((Path('/root/project/src')/n).read_bytes()).hexdigest()==sha
    archive=Path('/artifacts/reference_compiler_cache')/(torch.cuda.get_device_name().replace(' ','_')+'_triton371.tar.gz')
    if archive.exists():
        with tarfile.open(archive) as f:f.extractall('/tmp/reference-benchmark-triton',filter='data')
    return run(c,Path('/artifacts/forecast_reference_train')/c['run_name'],persist=volume.commit)
def plan():
    p=json.loads((ROOT/'outputs/adapt_context/approved_plan.json').read_text());base=[c for c in p['configs'] if c['arm']=='full' and c['adaptation']['length']==16384]
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_history_gradient_%H%M%S');configs=[]
    for old in base:
        for arm in ['full','detach','reset']:
            c=copy.deepcopy(old);seed=c['training']['seed'];c.update(kind='history_gradient',arm=arm,condition=arm,run_name=f'{stamp}_{arm}_s{seed}',gate_profile=False,preflight=False)
            c['source_sha256']={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
            c['adaptation']['checkpoint_steps']=[100,250,500,1000]
            c['forward_execution']='layerwise_batched_v1'
            c['implementation_benchmark']={'run_name':'alex_261129_history_gradient_bench_182249','path':'/artifacts/history_gradient_benchmarks/alex_261129_history_gradient_bench_182249/benchmark.json'}
            c['adapt_eval'].update(validation_seed=93090001,validation_series=256,validation_histories=[512,4096,16384,65536],test_seed=93090003,test_series=2048,primary_step=1000,bootstrap_seed=93090004)
            c['modal'].update(gpu='A100-80GB',max_containers=9,memory_mib=24576,timeout_seconds=5400,work_soft_limit_seconds=5280,train_soft_limit_seconds=5280)
            configs.append(c)
    return dict(batch_name=stamp,configs=configs,workers=9,launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal();p=json.loads(Path(plan_file).read_text()) if plan_file else plan()
    assert len(p['configs'])==9 and {(c['arm'],c['training']['seed']) for c in p['configs']}=={(a,s) for a in ['full','detach','reset'] for s in [185,186,188]}
    assert p['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for c in p['configs']:
        assert c['adaptation']['steps']==1000 and c['adaptation']['tokens_per_step']==131072 and c['adaptation']['length']==16384 and c['adaptation']['data_seed']==94030003
        assert c['modal']['timeout_seconds']==5400 and c['modal']['work_soft_limit_seconds']==5280
        assert c['forward_execution']=='layerwise_batched_v1' and not c['preflight']
        for n,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest()==sha
    if action=='dry-run':print(json.dumps(p,indent=2));return
    assert action=='launch'
    checked=json.loads((ROOT/'results/2026-11-29-history-gradient-benchmark/benchmark.json').read_text())
    assert checked['status']=='finished'
    for c in p['configs']:
        assert checked['config']['parent_config']['model']==c['model']
        assert checked['config']['parent_config']['adaptation']==c['adaptation']
        for name in SOURCES:
            if name!='forecast_history_gradient.py':assert checked['config']['source_sha256'][name]==c['source_sha256'][name]
    out=ROOT/'outputs/forecast_reference_train_control'/p['batch_name'];out.mkdir(parents=True,exist_ok=False);(out/'resolved_plan.json').write_text(json.dumps(p,indent=2));calls={}
    def submit(c):
        calls[c['run_name']]=experiment.spawn(c).object_id
        (out/'calls.json').write_text(json.dumps(calls,indent=2));print(json.dumps(dict(event='submitted',run=c['run_name'],call=calls[c['run_name']])),flush=True)
    for c in p['configs']:submit(c)
    pending=dict(calls)
    while pending:
        for name,call in list(pending.items()):
            try:r=modal.FunctionCall.from_id(call).get(timeout=0)
            except (TimeoutError,modal.exception.TimeoutError):continue
            except modal.exception.ConnectionError as e:
                print(json.dumps(dict(event='monitor_connection_error',run=name,error=type(e).__name__)),flush=True);continue
            except Exception as e:r=dict(status='failed',error=type(e).__name__+': '+str(e)[:1000])
            (out/f'{name}.json').write_text(json.dumps(r,indent=2));del pending[name];print(json.dumps(dict(event='completed',run=name,status=r['status'],error=r.get('error'))),flush=True)
        if pending:time.sleep(10)
