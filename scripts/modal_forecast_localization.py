"""Approved 18 localization adaptations and six duration extensions."""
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
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_selective_reset.py','forecast_replay_reference.py','forecast_component_adapt.py','forecast_matched_baseline_eval.py']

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
    .env({'PYTHONPATH':'/root/project/src','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false',
          'FLA_CONV_BACKEND':'triton','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
          'TRITON_CACHE_DIR':'/tmp/reference-benchmark-triton','TRITON_F32_DEFAULT':'ieee'}))
for name in SOURCES:
    image=image.add_local_file(ROOT/'src'/name,remote_path=f'/root/project/src/{name}')
volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
app=modal.App('project182-gdn-localization-adaptation')

@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=1800,retries=0,
    max_containers=24,scaledown_window=2,secrets=[modal.Secret.from_name('project182-wandb')],volumes={'/artifacts':volume})
def experiment(config,run_name):
    import tarfile
    import torch
    from forecast_component_adapt import run
    volume.reload()
    for name,sha in config['source_sha256'].items():
        assert hashlib.sha256((Path('/root/project/src')/name).read_bytes()).hexdigest()==sha
    assert config['modal']['profile']==PROFILE
    key=torch.cuda.get_device_name().replace(' ','_')
    archive=Path('/artifacts/reference_compiler_cache')/f'{key}_triton371.tar.gz'
    if archive.exists():
        with tarfile.open(archive) as handle: handle.extractall('/tmp/reference-benchmark-triton',filter='data')
    return run(config,Path('/artifacts/forecast_reference_train')/run_name,persist=volume.commit)


NEW_ARMS=['all_keys','last_block','all_blocks','all_keys_alpha','all_keys_beta','all_keys_conv']
SEEDS=[185,186,188]

def make_plan():
    original=json.loads((ROOT/'outputs/component_adapt/approved_plan.json').read_text())
    parents=[c for c in original['configs'] if c['arm']=='query' and c['training']['seed'] in SEEDS]
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_gdn_localization_%H%M%S')
    hashes={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    configs=[]
    for old in parents:
      for arm in NEW_ARMS:
        c=copy.deepcopy(old);seed=c['training']['seed']
        c.update(arm=arm,condition=arm,purpose='Layer and key-update localization',source_sha256=hashes,run_name=f'{stamp}_{arm}_s{seed}')
        c['modal']['max_containers']=24
        configs.append(c)
    for arm,directory in [('key','2026-11-26-gdn-projection-adaptation'),('full','2026-11-26-gdn-component-adaptation')]:
      for seed in SEEDS:
        path=next((ROOT/'results'/directory/'raw').glob(f'*_{arm}_s{seed}'))
        m=json.loads((path/'manifest.json').read_text());assert m['status']=='finished' and m['completed_steps']==250
        c=copy.deepcopy(m['config']);condition=arm+'_extended'
        c.update(kind='component_extension',condition=condition,purpose='Continue existing optimizer at LR floor through total adaptation step 1000',
            source_sha256=hashes,run_name=f'{stamp}_{condition}_s{seed}',
            checkpoint_path=f'/artifacts/forecast_reference_train/{path.name}/state_step_250.pt',checkpoint_sha256=m['checkpoints']['250'],
            resume_adaptation_step=250,resume_parent_run=path.name,resume_trainable_sha256=m['trainable_parameter_sha256_after'],
            resume_frozen_sha256=m['frozen_parameter_sha256_after'],resume_training_data_sha256=m['training_data_sha256'])
        c['adaptation'].update(steps=1000,total_training_tokens=131072000,fresh_optimizer=False,learning_rate=3e-6,min_learning_rate=3e-6,
            schedule='constant',warmup_positions=0,checkpoint_steps=[500,1000])
        c['adapt_eval']['primary_step']=1000;c['modal']['max_containers']=24
        configs.append(c)
    return dict(batch_name=stamp,configs=configs,workers=24,fresh_adaptations=18,extensions=6,seeds=SEEDS,
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal()
    plan=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
    assert len(plan['configs'])==24
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert {(c['condition'],c['training']['seed']) for c in plan['configs']}=={(a,s) for a in NEW_ARMS+['key_extended','full_extended'] for s in SEEDS}
    original=json.loads((ROOT/'outputs/component_adapt/approved_plan.json').read_text())['configs'][0]
    for c in plan['configs']:
        assert c['model']['family']=='gated_deltanet' and c['model']['layers']==4 and c['model']['width']==256
        assert c['training']['lengths']==[512] and c['training']['total_training_tokens']==327680000
        assert c['adapt_eval']['test_seed']==93040003 and c['adapt_eval']['test_series']==2048
        if c['kind']=='component_adaptation':assert c['adaptation']==original['adaptation'] and c['adapt_eval']==original['adapt_eval']
        else:
            assert c['resume_adaptation_step']==250 and c['adaptation']['steps']==1000
            assert c['adaptation']['schedule']=='constant' and c['adaptation']['learning_rate']==3e-6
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
            except modal.exception.ConnectionError as exc:
                print(json.dumps({'event':'monitor_connection_error','run':name,'error':str(exc)[:300]}),flush=True)
                continue
            except Exception as exc:r={'status':'failed','error':type(exc).__name__+': '+str(exc)[:1000]}
            (out/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n');del pending[name]
            print(json.dumps({'event':'completed','run':name,'status':r['status']}),flush=True)
        if pending: time.sleep(10)
