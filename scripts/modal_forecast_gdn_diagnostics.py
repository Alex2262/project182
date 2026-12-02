"""Approved frozen GDN gate profiles and history replay; personal workspace; no automatic retries."""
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
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_gdn_diagnostics.py','forecast_replay_reference.py']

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
app=modal.App('project182-gdn-gates-replay')

@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=1200,retries=0,
    max_containers=8,scaledown_window=2,volumes={'/artifacts':volume})
def experiment(config,run_name):
    import tarfile
    import torch
    from forecast_gdn_diagnostics import run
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
    baseline=ROOT/'results/2026-11-25-fixed512-baseline-three-seeds'
    old=json.loads((baseline/'summary.json').read_text())
    parents=[];extensions={}
    for row in old['sources']:
        path=baseline/'raw'/row['run'];m=json.loads((path/'manifest.json').read_text());c=m['config']
        if c['model']['family']!='gated_deltanet' or c['training']['seed'] not in (185,186):continue
        if c.get('kind')=='evaluation_only':extensions[c['training']['seed']]=c['run_name']
        else:parents.append(m)
    new=ROOT/'results/2026-11-25-ar-context-sweep'
    for c in json.loads((new/'resolved_plan.json').read_text())['configs']:
        if c['model']['family']=='gated_deltanet':parents.append(json.loads((new/'raw'/c['run_name']/'manifest.json').read_text()))
    assert len(parents)==8
    source_hashes={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_gdn_gates_replay_%H%M%S')
    configs=[]
    for m in sorted(parents,key=lambda m:(m['config']['training']['lengths'][0],m['config']['training']['seed'])):
        c=copy.deepcopy(m['config']);length=c['training']['lengths'][0];seed=c['training']['seed'];parent=c['run_name']
        c.update(kind='gate_profile_and_replay',purpose='Frozen checkpoint diagnostics; no gate interventions or optimizer steps',source_sha256=source_hashes,
            checkpoint_path=f'/artifacts/forecast_reference_train/{parent}/state_step_2500.pt',checkpoint_sha256=m['checkpoints']['2500'],
            endpoint_reference_path=f'/artifacts/forecast_reference_train/{extensions[seed] if length==512 else parent}/predictions_step_2500.npz',
            original_run_name=parent,run_name=f'{stamp}_l{length}_s{seed}')
        c['diagnostics']=dict(seed=920000000,series=512,profile_series=128,query=65536,windows=[512,1024,2048,4096,8192,16384,32768,65536],batch_size=8,soft_limit_seconds=1100)
        c['modal'].update(timeout_seconds=1200,max_containers=8,budget_usd=12)
        configs.append(c)
    return dict(batch_name=stamp,configs=configs,budget_usd=12,workers=8,concurrent_workers=8,
        max_worker_seconds=1200,estimated_max_compute_usd=8*1202*(.001097+4*.0000131+16*.00000222),
        cost_basis='Historical project H100 plus CPU and RAM estimate; excludes storage; actual provider billing applies',
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal()
    plan=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
    assert len(plan['configs'])==8 and plan['estimated_max_compute_usd']<plan['budget_usd']
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert {(c['training']['lengths'][0],c['training']['seed']) for c in plan['configs']}=={(l,s) for l in (512,1024,2048,4096) for s in (185,186)}
    for c in plan['configs']:
        assert c['model']['family']=='gated_deltanet' and c['model']['layers']==4 and c['model']['width']==256
        assert c['training']['learning_rate']==1e-4 and c['training']['total_training_tokens']==327680000
        assert c['diagnostics']['profile_series']%c['diagnostics']['batch_size']==0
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
