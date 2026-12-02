"""Approved 35 GDN adaptations and eight frozen baseline evaluations."""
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
app=modal.App('project182-gdn-projection-adaptation')

@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=1800,retries=0,
    max_containers=35,scaledown_window=2,secrets=[modal.Secret.from_name('project182-wandb')],volumes={'/artifacts':volume})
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


@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=3600,retries=0,
    max_containers=8,scaledown_window=2,volumes={'/artifacts':volume})
def baseline_evaluation(config,run_name):
    from forecast_matched_baseline_eval import run
    volume.reload()
    assert config['modal']['profile']==PROFILE
    for name,sha in config['source_sha256'].items():
        assert hashlib.sha256((Path('/root/project/src')/name).read_bytes()).hexdigest()==sha
    return run(config,Path('/artifacts/forecast_reference_train')/run_name,persist=volume.commit)

NEW_ARMS=['key','value','query_key','query_value','key_value','query_key_value','joint_readout']
SEEDS=[185,186,188,189,190]

def make_plan():
    previous=json.loads((ROOT/'outputs/component_adapt/approved_plan.json').read_text())
    parents=[c for c in previous['configs'] if c['arm']=='query']
    assert sorted(c['training']['seed'] for c in parents)==SEEDS
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_gdn_projection_adapt_%H%M%S')
    source_hashes={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    adaptations=[];baselines=[]
    for old in parents:
      for arm in NEW_ARMS:
        c=copy.deepcopy(old);seed=c['training']['seed']
        c.update(arm=arm,purpose='Matched final-layer projection or joint readout adaptation',source_sha256=source_hashes,run_name=f'{stamp}_{arm}_s{seed}')
        c['modal']['max_containers']=35
        adaptations.append(c)
    # Frozen 512-trained Transformer parents, all three existing baseline seeds.
    base=ROOT/'results/2026-11-25-fixed512-baseline-three-seeds'
    for item in json.loads((base/'summary.json').read_text())['sources']:
        m=json.loads((base/'raw'/item['run']/'manifest.json').read_text());c=copy.deepcopy(m['config'])
        if c['model']['family']!='transformer_nope':continue
        c.update(checkpoint_path=f"/artifacts/forecast_reference_train/{item['run']}/state_step_2500.pt",checkpoint_sha256=m['checkpoints']['2500'])
        baselines.append(c)
    for source in json.loads((ROOT/'results/2026-11-26-gdn-head-probes-five-seeds/summary.json').read_text())['sources']:
        c=copy.deepcopy(json.loads((ROOT/source/'manifest.json').read_text())['config'])
        if c['training']['lengths']==[4096]:baselines.append(c)
    for c in baselines:
        c.pop('probe',None);family=c['model']['family'];seed=c['training']['seed']
        c.update(kind='matched_baseline_evaluation',arm='baseline_'+family,
            source_sha256=source_hashes,run_name=f'{stamp}_baseline_{family}_s{seed}')
        c['adapt_eval']=copy.deepcopy(parents[0]['adapt_eval'])
        c['adapt_eval'].update(batch_size=4 if family=='transformer_nope' else 8,chunk_length=2048 if family=='transformer_nope' else 4096)
        c['modal'].update(profile=PROFILE,timeout_seconds=3600,work_soft_limit_seconds=3540,max_containers=8,memory_mib=16384,retries=0)
    # Submit baseline evaluations first so long Transformer inference starts promptly.
    return dict(batch_name=stamp,configs=baselines+adaptations,workers=43,
        adaptations=35,baseline_evaluations=8,previous_batch=previous['batch_name'],
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal()
    plan=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
    assert len(plan['configs'])==43
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    adaptations=[c for c in plan['configs'] if c['kind']=='component_adaptation']
    baselines=[c for c in plan['configs'] if c['kind']=='matched_baseline_evaluation']
    assert {(c['arm'],c['training']['seed']) for c in adaptations}=={(a,s) for a in NEW_ARMS for s in SEEDS}
    assert {(c['model']['family'],c['training']['seed']) for c in baselines}=={('transformer_nope',s) for s in [185,186,187]}|{('gated_deltanet',s) for s in SEEDS}
    original=json.loads((ROOT/'outputs/component_adapt/approved_plan.json').read_text())['configs'][0]
    for c in plan['configs']:
        assert c['model']['layers']==4 and c['model']['width']==256
        assert c['training']['learning_rate']==1e-4 and c['training']['total_training_tokens']==327680000
        assert c['adapt_eval']['test_seed']==93040003 and c['adapt_eval']['test_series']==2048
        if c['kind']=='component_adaptation':
            assert c['adaptation']==original['adaptation'] and c['adapt_eval']==original['adapt_eval']
            assert c['training']['lengths']==[512]
        for name,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==sha
    if action=='dry-run':
        print(json.dumps(plan,indent=2));return
    if action!='launch': raise ValueError(action)
    out=ROOT/'outputs/forecast_reference_train_control'/plan['batch_name'];out.mkdir(parents=True,exist_ok=False)
    (out/'resolved_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    calls={}
    for c in plan['configs']:
        function=baseline_evaluation if c['kind']=='matched_baseline_evaluation' else experiment
        call=function.spawn(c,c['run_name']);calls[c['run_name']]=call.object_id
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
