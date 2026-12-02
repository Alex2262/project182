"""Approved ten-run fixed-512 GDN learning-rate and seed sweep; personal workspace; no automatic retries."""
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
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py']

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
app=modal.App('project182-gdn-fixed512')

@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=2700,retries=0,
    max_containers=10,scaledown_window=2,volumes={'/artifacts':volume},secrets=[secret])
def experiment(config,run_name):
    import tarfile
    import torch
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
    import yaml
    base=yaml.safe_load((ROOT/'src/conf/forecast_reference_40k.yaml').read_text())
    base['source_sha256']={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    plans=[]
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_gdn512_lr_%H%M%S')
    grid=[(256,lr,seed) for lr in (1e-5,3e-5,1e-4,3e-4,1e-3) for seed in (185,186)]
    for index,(batch,lr,seed) in enumerate(grid,1):
        c=copy.deepcopy(base)
        c['protocol_version']=2
        c['purpose']='Fixed-512 GDN LR search with two seeds at identical 327680000 positions'
        c['model']['family']='gated_deltanet'
        steps=640000//batch
        c['arm']=f'b{batch}_lr{lr:g}'
        c['training'].pop('seeds');c['training'].pop('peak_learning_rates');c['training'].pop('warmup_steps')
        c['training'].update(seed=seed,learning_rate=lr,min_learning_rate=lr*.1,
            effective_data_seed=410300000+100000*(seed-185), total_training_tokens=327680000,
            lengths=[512],batch_size=batch,microbatch_size=min(batch,64),
            gradient_accumulation_steps=max(1,batch//64),
            tokens_per_step=batch*512,steps=steps,warmup_positions=8192000,
            checkpoint_steps=[steps//4,steps//2,steps*3//4,steps],log_every=25,
            sampler='fixed_blocks_256_v1',series_per_run=640000,
            expected_training_data_sha256='5791f1b914df6b62defd024aa086a23d221d7ae465ec38933c280ea1895a61e7' if seed==185 else '169560a5c219daff3a35f8a889e565970f02c8b5a0ccbcaaf04ad79f28b99446')
        c['evaluation'].update(origins=[512,1024,2048,4096,8192,16384],window=512,
            policies=['full','window512'],batch_size=8,
            during_training_every=steps//20,precision_audit_enabled=False)
        c['run_name']=f'{stamp}_r{index:02d}_{c["arm"]}_s{seed}'
        plans.append(c)
    return {'batch_name':stamp,'budget_usd':40,'configs':plans,
            'max_worker_seconds':2700,'workers':10,'concurrent_workers':10,
            'estimated_max_compute_usd':10*2702*(.001097+4*.0000131+16*.00000222),
            'cost_basis':'Existing project H100/CPU/RAM rate estimate; excludes storage',
            'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal()
    plan=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
    assert len(plan['configs'])==10 and plan['budget_usd']==40 and plan['estimated_max_compute_usd']<40
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for c in plan['configs']:
        assert c['training']['steps']*c['training']['tokens_per_step']==327680000
        assert c['training']['lengths']==[512] and c['training']['seed'] in (185,186)
        assert c['training']['batch_size']==256 and c['training']['steps']==2500
        assert c['training']['microbatch_size']==64 and c['training']['gradient_accumulation_steps']==4
        assert c['training']['batch_size']*512==c['training']['tokens_per_step']
        assert c['model']['family']=='gated_deltanet'
        assert c['model']['layers']==4 and c['model']['width']==256
        assert c['training']['schedule']=='warmup_cosine'
        for name,sha in c['source_sha256'].items(): assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==sha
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
