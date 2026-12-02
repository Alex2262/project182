"""Approved twelve-run fixed-context AR(1) training sweep; personal workspace; no automatic retries."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import copy
import hashlib
import json
import os
import time
import modal

ROOT=Path(__file__).resolve().parents[1]
PROFILE='alexander-tian'
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_context_train.py']

def personal():
    if modal.is_local():
        from modal import config
        assert os.environ.get('MODAL_PROFILE')==config._profile==PROFILE
        assert not any(os.environ.get(k) for k in ['MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID','MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY','MODAL_CONFIG_PATH','MODAL_SERVER_URL'])
personal()
image=(modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.10.0',index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('transformers==5.6.2','flash-linear-attention==0.6.0','fla-core==0.6.0','numpy==2.2.6','scipy==1.16.3','PyYAML==6.0.3')
    .pip_install('triton==3.7.1')
    .pip_install('wandb==0.31.1')
    .env({'PYTHONPATH':'/root/project/src','OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false',
          'FLA_CONV_BACKEND':'triton','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
          'TRITON_CACHE_DIR':'/tmp/reference-benchmark-triton','TRITON_F32_DEFAULT':'ieee'}))
for name in SOURCES:
    image=image.add_local_file(ROOT/'src'/name,remote_path=f'/root/project/src/{name}')
volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
secret=modal.Secret.from_name('project182-wandb',required_keys=['WANDB_API_KEY'])
app=modal.App('project182-ar-context-sweep')

@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=2700,retries=0,
    max_containers=12,scaledown_window=2,volumes={'/artifacts':volume},secrets=[secret])
def experiment(config,run_name):
    import tarfile
    import torch
    from forecast_context_train import run
    volume.reload()
    for name,sha in config['source_sha256'].items():
        assert hashlib.sha256((Path('/root/project/src')/name).read_bytes()).hexdigest()==sha
    assert config['modal']['profile']==PROFILE
    key=torch.cuda.get_device_name().replace(' ','_')
    archive=Path('/artifacts/reference_compiler_cache')/f'{key}_triton371.tar.gz'
    if archive.exists():
        with tarfile.open(archive) as handle: handle.extractall('/tmp/reference-benchmark-triton',filter='data')
    return run(config,Path('/artifacts/forecast_reference_train')/run_name,persist=volume.commit)


def make_plan():
    old=json.loads((ROOT/'results/2026-11-25-gdn-fixed512/resolved_plan.json').read_text())
    base=next(c for c in old['configs'] if c['training']['learning_rate']==1e-4 and c['training']['seed']==185)
    source_hashes={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_ar_context_%H%M%S')
    configs=[]
    for length in (1024,2048,4096):
        for family in ('transformer_nope','gated_deltanet'):
            for seed in (185,186):
                c=copy.deepcopy(base)
                c['kind']='training';c['protocol_version']=3
                c['purpose']='AR(1) fixed-context sweep with identical total positions, positions per step, steps, and LR schedule'
                c['source_sha256']=source_hashes
                c['model']['family']=family
                batch=131072//length
                c['arm']=f'context{length}'
                c['training'].update(lengths=[length],batch_size=batch,microbatch_size=batch//4,
                    gradient_accumulation_steps=4,seed=seed,effective_data_seed=410300000+100000*(seed-185),
                    series_per_run=2500*batch,expected_training_data_sha256=None)
                c['evaluation'].update(origins=[512,1024,2048,4096,8192,16384,32768,65536],
                    checkpoint_origins=[512,1024,2048,4096,8192,16384],window=512,policies=['full','window512'],
                    precision_audit_enabled=False)
                c['modal'].update(max_containers=12,budget_usd=40)
                c['run_name']=f'{stamp}_l{length}_{family}_s{seed}'
                configs.append(c)
    return dict(batch_name=stamp,configs=configs,budget_usd=40,workers=12,concurrent_workers=12,
        max_worker_seconds=2700,estimated_max_compute_usd=12*2702*(.001097+4*.0000131+16*.00000222),
        cost_basis='Historical project rate estimate for H100 plus CPU and RAM; excludes storage; provider billing applies',
        comparison='Existing fixed-512 baseline; fewer independent training series at longer context',
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal()
    plan=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
    assert len(plan['configs'])==12 and plan['estimated_max_compute_usd']<plan['budget_usd']
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    expected={(length,family,seed) for length in (1024,2048,4096) for family in ('transformer_nope','gated_deltanet') for seed in (185,186)}
    assert {(c['training']['lengths'][0],c['model']['family'],c['training']['seed']) for c in plan['configs']}==expected
    for c in plan['configs']:
        t=c['training'];length=t['lengths'][0]
        assert t['steps']==2500 and t['tokens_per_step']==131072
        assert t['steps']*t['tokens_per_step']==t['total_training_tokens']==327680000
        assert t['batch_size']*length==131072 and t['microbatch_size']*4==t['batch_size']
        assert t['gradient_accumulation_steps']==4 and t['series_per_run']==2500*t['batch_size']
        assert t['learning_rate']==1e-4 and t['min_learning_rate']==1e-5
        assert t['schedule']=='warmup_cosine' and t['warmup_positions']==8192000
        assert c['model']['layers']==4 and c['model']['width']==256
        assert c['evaluation']['origins']==[512,1024,2048,4096,8192,16384,32768,65536]
        for name,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==sha
    if action=='dry-run':
        print(json.dumps(plan,indent=2));return
    if action!='launch': raise ValueError(action)
    out=ROOT/'outputs/forecast_reference_train_control'/plan['batch_name'];out.mkdir(parents=True,exist_ok=False)
    (out/'resolved_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    calls={}
    for c in plan['configs']:
        call=experiment.spawn(c,c['run_name']);calls[c['run_name']]=call.object_id
        (out/'calls.json').write_text(json.dumps(calls,indent=2)+'\n')
        print(json.dumps({'event':'submitted','run':c['run_name'],'call_id':call.object_id}),flush=True)
    print(json.dumps({'event':'all_submitted','control':str(out),'calls':calls}),flush=True)
    pending=dict(calls)
    while pending:
        for name,call_id in list(pending.items()):
            try:
                r=modal.FunctionCall.from_id(call_id).get(timeout=0)
            except (modal.exception.FunctionTimeoutError,modal.exception.OutputExpiredError) as exc:
                r={'status':'failed','error':str(exc)}
            except (TimeoutError,modal.exception.TimeoutError):continue
            except Exception as exc:r={'status':'failed','error':type(exc).__name__+': '+str(exc)[:1000]}
            (out/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n');del pending[name]
            print(json.dumps({'event':'completed','run':name,'status':r['status']}),flush=True)
        if pending: time.sleep(10)
