"""Fixed baseline seed replications and GDN history extension; personal workspace; no automatic retries."""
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
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_fixed512_evaluate.py']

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
app=modal.App('project182-fixed512-baseline-seeds')

@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=2700,retries=0,
    max_containers=5,scaledown_window=2,volumes={'/artifacts':volume},secrets=[secret])
def experiment(config,run_name):
    import tarfile
    import torch
    if config['kind']=='evaluation_only':
        from forecast_fixed512_evaluate import run
    else:
        from forecast_fixed512_train import run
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
    source_hashes={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    old=json.loads((ROOT/'results/2026-11-25-gdn-fixed512/resolved_plan.json').read_text())
    parents=[c for c in old['configs'] if c['training']['learning_rate']==1e-4]
    base=parents[0]
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_fixed512_seeds_%H%M%S')
    configs=[]
    for family,seed in [('transformer_nope',186),('transformer_nope',187),('gated_deltanet',187)]:
        c=copy.deepcopy(base);c['kind']='training';c['purpose']='Replicate fixed 512 baseline without changing training settings'
        c['model']['family']=family;c['training']['seed']=seed
        c['training']['effective_data_seed']=410300000+100000*(seed-185)
        c['training']['expected_training_data_sha256']='169560a5c219daff3a35f8a889e565970f02c8b5a0ccbcaaf04ad79f28b99446' if seed==186 else None
        c['source_sha256']=source_hashes;c['run_name']=f'{stamp}_{family}_s{seed}'
        configs.append(c)
    for seed in (185,186,187):
        parent=next((c for c in parents if c['training']['seed']==seed),configs[2])
        c=copy.deepcopy(parent);c.update(kind='evaluation_only',purpose='Frozen GDN checkpoint evaluation at 32k and 64k',source_sha256=source_hashes)
        c['run_name']=f'{stamp}_gdn_long_s{seed}'
        c['evaluation']['origins']=[512,32768,65536]
        c['checkpoint_path']=f"/artifacts/forecast_reference_train/{parent['run_name']}/state_step_2500.pt"
        if seed<187:
            manifest=json.loads((ROOT/'results/2026-11-25-gdn-fixed512/raw'/parent['run_name']/'manifest.json').read_text())
            c['checkpoint_sha256']=manifest['checkpoints']['2500']
        else:c['depends_on']=parent['run_name'];c['checkpoint_sha256']=None
        configs.append(c)
    return dict(batch_name=stamp,configs=configs,max_concurrent_workers=5,budget_usd=20,
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal()
    plan=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert len(plan['configs'])==6
    for c in plan['configs']:
        t=c['training'];assert t['steps']==2500 and t['batch_size']==256 and t['lengths']==[512]
        assert t['learning_rate']==1e-4 and t['steps']*t['tokens_per_step']==327680000
        assert t['microbatch_size']==64 and t['gradient_accumulation_steps']==4
        assert c['model']['layers']==4 and c['model']['width']==256
        for n,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest()==sha
    if action=='dry-run':print(json.dumps(plan,indent=2));return
    assert action=='launch'
    out=ROOT/'outputs/forecast_reference_train_control'/plan['batch_name'];out.mkdir(parents=True,exist_ok=False)
    def save_plan():(out/'resolved_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    save_plan();pending={};calls={};waiting=[]
    def submit(c):
        call=experiment.spawn(c,c['run_name']);pending[c['run_name']]=call.object_id;calls[c['run_name']]=call.object_id
        (out/'calls.json').write_text(json.dumps(calls,indent=2)+'\n')
        print(json.dumps(dict(event='submitted',run=c['run_name'],call_id=call.object_id)),flush=True)
    for c in plan['configs']:
        if c.get('depends_on'):waiting.append(c)
        else:submit(c)
    while pending:
        for name,call_id in list(pending.items()):
            try:r=modal.FunctionCall.from_id(call_id).get(timeout=0)
            except (modal.exception.FunctionTimeoutError,modal.exception.OutputExpiredError) as exc:r=dict(status='failed',error=str(exc))
            except (TimeoutError,modal.exception.TimeoutError):continue
            except Exception as exc:r=dict(status='failed',error=type(exc).__name__+': '+str(exc)[:1000])
            (out/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n');del pending[name]
            print(json.dumps(dict(event='completed',run=name,status=r['status'])),flush=True)
            for c in waiting[:]:
                if c['depends_on']!=name:continue
                waiting.remove(c)
                if r['status']!='finished':
                    (out/f"{c['run_name']}.json").write_text(json.dumps(dict(status='blocked_parent_failed')));continue
                c['checkpoint_sha256']=r['checkpoints']['2500'];save_plan();submit(c)
        if pending:time.sleep(10)
