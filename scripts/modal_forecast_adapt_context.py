"""Approved 18 iso-token adaptation-context runs, each 1000 steps."""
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
app=modal.App('project182-gdn-adaptation-context')

@app.function(image=image,gpu='H100',cpu=4,memory=16384,timeout=1800,retries=0,
    max_containers=18,scaledown_window=2,secrets=[modal.Secret.from_name('project182-wandb')],volumes={'/artifacts':volume})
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


NEW_ARMS=['full','all_keys_alpha_projection']
LENGTHS=[4096,8192,16384]
SEEDS=[185,186,188]

def make_plan():
    original=json.loads((ROOT/'outputs/component_adapt/approved_plan.json').read_text())
    parents=[c for c in original['configs'] if c['arm']=='query' and c['training']['seed'] in SEEDS]
    stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_gdn_adapt_context_%H%M%S')
    hashes={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    configs=[]
    names=json.loads(next((ROOT/'results/2026-11-26-gdn-component-adaptation/raw').glob('*_full_s185/manifest.json')).read_text())['trainable_names']
    for length in LENGTHS:
      for old in parents:
       for arm in NEW_ARMS:
        c=copy.deepcopy(old);seed=c['training']['seed'];condition=('full' if arm=='full' else 'key_alpha')+f'_l{length}'
        expected=names if arm=='full' else [n for n in names if n.startswith('backbone.layers.') and ('.attn.k_proj.' in n or '.attn.a_proj.' in n)]
        c.update(arm=arm,condition=condition,purpose='Matched steps and positions across adaptation contexts and trainable subsets',
            gate_profile=True,source_sha256=hashes,expected_trainable_names=sorted(expected),run_name=f'{stamp}_{condition}_s{seed}')
        c['modal']['max_containers']=18
        c['adaptation'].update(length=length,batch_size=131072//length,microbatch_size=32768//length,
            gradient_accumulation_steps=4,steps=1000,total_training_tokens=131072000,warmup_positions=5242880,
            checkpoint_steps=[25,50,100,250,500,1000])
        c['adapt_eval']['primary_step']=1000
        configs.append(c)
    return dict(batch_name=stamp,configs=configs,workers=18,fresh_adaptations=18,extensions=0,seeds=SEEDS,
        adaptation_lengths=LENGTHS,launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())



@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
    personal()
    plan=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
    assert len(plan['configs'])==18
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert {(c['arm'],c['adaptation']['length'],c['training']['seed']) for c in plan['configs']}=={(a,l,s) for a in NEW_ARMS for l in LENGTHS for s in SEEDS}
    original=json.loads((ROOT/'outputs/component_adapt/approved_plan.json').read_text())['configs'][0]
    for c in plan['configs']:
        assert c['model']['family']=='gated_deltanet' and c['model']['layers']==4 and c['model']['width']==256
        assert c['training']['lengths']==[512] and c['training']['total_training_tokens']==327680000
        assert c['adapt_eval']['test_seed']==93040003 and c['adapt_eval']['test_series']==2048
        expected=copy.deepcopy(original['adaptation']);length=c['adaptation']['length']
        expected.update(length=length,batch_size=131072//length,microbatch_size=32768//length,
            gradient_accumulation_steps=4,steps=1000,total_training_tokens=131072000,warmup_positions=5242880,
            checkpoint_steps=[25,50,100,250,500,1000])
        expected_eval=copy.deepcopy(original['adapt_eval']);expected_eval['primary_step']=1000
        assert c['kind']=='component_adaptation' and c['adaptation']==expected and c['adapt_eval']==expected_eval
        assert c['adaptation']['batch_size']*length==131072 and c['adaptation']['microbatch_size']*length==32768
        assert c['adaptation']['fresh_optimizer'] and not c.get('resume_adaptation_step')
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
