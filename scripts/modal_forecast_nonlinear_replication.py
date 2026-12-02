"""Approved three all-layer K-only controls at 16k and 1000 steps."""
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
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_selective_reset.py','forecast_replay_reference.py','forecast_component_adapt.py','forecast_matched_baseline_eval.py','forecast_memory_diagnostics.py','forecast_scalar_decay.py','forecast_parameter_swaps.py','forecast_nonlinear_data.py','forecast_nonlinear_replication.py']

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
app=modal.App('project182-nonlinear-replication')


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=24576,timeout=2700,retries=0,max_containers=16,scaledown_window=2,secrets=[modal.Secret.from_name('project182-wandb')],volumes={'/artifacts':volume})
def experiment(c):
 import torch,tarfile
 from forecast_nonlinear_replication import run
 volume.reload()
 for n,sha in c['source_sha256'].items():assert hashlib.sha256((Path('/root/project/src')/n).read_bytes()).hexdigest()==sha
 archive=Path('/artifacts/reference_compiler_cache')/(torch.cuda.get_device_name().replace(' ','_')+'_triton371.tar.gz')
 if archive.exists():
  with tarfile.open(archive) as f:f.extractall('/tmp/reference-benchmark-triton',filter='data')
 return run(c,Path('/artifacts/forecast_reference_train')/c['run_name'],persist=volume.commit)

@app.function(image=image,cpu=4,memory=24576,timeout=2700,retries=0,max_containers=2,volumes={'/artifacts':volume})
def prepare_cohort(config,root):
 from forecast_nonlinear_replication import prepare
 return prepare(config,root,persist=volume.commit)


def make_plan():
 stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_nonlinear_replication_%H%M%S');configs=[]
 summary=json.loads((ROOT/'results/2026-11-25-nonlinear-fixed512/summary.json').read_text())
 parents={}
 for r in summary['recovery_mapping']:
  m=json.loads((ROOT/'results/2026-11-25-nonlinear-fixed512/raw'/r['completed_run']/'manifest.json').read_text())
  c=m['config'];parents[c['data']['dimension'],c['training']['seed'],c['model']['family']]=(r['completed_run'],m)
 for d in [8,32]:
  for seed in [185,186]:
   for arm in ['baseline4k','full','keys','keys_scalar','transformer_eval']:
    family='transformer_nope' if arm=='transformer_eval' else 'gated_deltanet'
    name,m=parents[d,seed,family];c=copy.deepcopy(m['config'])
    for k in list(c):
     if k.startswith('resume_'):del c[k]
    c.update(arm=arm,run_name=f'{stamp}_d{d}_{arm}_s{seed}',kind='nonlinear_replication',dataset_root=f'/artifacts/nonlinear_replication_data/{stamp}')
    c['modal'].update(profile=PROFILE,gpu='A100-80GB',cpu=4,memory_mib=24576,timeout_seconds=2700,work_soft_limit_seconds=2580,retries=0)
    c['source_sha256']={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}
    c['evaluation']=dict(histories=[512,1024,2048,4096,8192,16384,32768,65536],validation_seed=93070001,validation_series=512,test_seed=93070003,test_series=2048,policies=['full','window512'],batch_size=8,chunk_length=4096)
    if arm!='baseline4k':c.update(checkpoint_path=f'/artifacts/forecast_reference_train/{name}/state_step_2500.pt',checkpoint_sha256=m['checkpoints']['2500'])
    base=arm=='baseline4k';steps=2500 if base else 1000;length=4096 if base else 16384
    c['recipe']=dict(steps=steps,length=length,batch_size=32 if base else 8,microbatch_size=8 if base else 2,gradient_accumulation_steps=4,
      tokens_per_step=131072,total_training_tokens=steps*131072,optimizer='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0.,grad_clip=1.,fresh_optimizer=True,
      learning_rate=1e-4 if base else 3e-5,min_learning_rate=1e-5 if base else 3e-6,schedule='warmup_cosine',warmup_positions=8192000 if base else 5242880,
      data_seed=c['training']['effective_data_seed'] if base else 94070003,checkpoint_steps=[625,1250,1875,2500] if base else [25,50,100,250,500,1000],objective='all_position_noisy_target_mse')
    if arm=='keys_scalar':c['recipe']['scalar_learning_rate']=3e-3
    configs.append(c)
 return dict(batch_name=stamp,configs=configs,training_runs=16,frozen_evaluations=4,gpu='A100-80GB',max_concurrent_gpu_workers=16,launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
 personal();p=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
 assert p['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 assert len(p['configs'])==20
 for c in p['configs']:
  tr=c['recipe'];assert tr['batch_size']*tr['length']==131072 and tr['microbatch_size']*4==tr['batch_size']
  assert tr['total_training_tokens']==tr['steps']*131072
  assert c['modal']['profile']==PROFILE and c['training']['seed'] in [185,186]
  assert c['model']['layers']==4 and c['model']['width']==256
  for n,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest()==sha
 if action=='dry-run':print(json.dumps(p,indent=2));return
 assert action=='launch'
 out=ROOT/'outputs/forecast_reference_train_control'/p['batch_name'];out.mkdir(parents=True,exist_ok=False)
 (out/'resolved_plan.json').write_text(json.dumps(p,indent=2)+'\n');calls={}
 roots=p['configs'][0]['dataset_root'];prep={d:prepare_cohort.spawn(dict(dimension=d),roots).object_id for d in [8,32]}
 (out/'preparation_calls.json').write_text(json.dumps(prep,indent=2));pending_prep=dict(prep)
 while pending_prep:
  for d,call in list(pending_prep.items()):
   try:r=modal.FunctionCall.from_id(call).get(timeout=0)
   except (TimeoutError,modal.exception.TimeoutError,modal.exception.ConnectionError):continue
   assert r['status']=='finished';(out/f'd{d}_dataset_manifest.json').write_text(json.dumps(r,indent=2));del pending_prep[d]
   for c in [x for x in p['configs'] if x['data']['dimension']==d and x['arm']!='transformer_eval']:
    calls[c['run_name']]=experiment.spawn(c).object_id
    (out/'calls.json').write_text(json.dumps(calls,indent=2));print(json.dumps(dict(event='submitted',run=c['run_name'])),flush=True)
  if pending_prep:time.sleep(5)
 # Frozen Transformer evaluations share the same evaluator and data.
 for c in [x for x in p['configs'] if x['arm']=='transformer_eval']:
  calls[c['run_name']]=experiment.spawn(c).object_id
  (out/'calls.json').write_text(json.dumps(calls,indent=2));print(json.dumps(dict(event='submitted',run=c['run_name'])),flush=True)
 pending=dict(calls)
 while pending:
  for name,call in list(pending.items()):
   try:r=modal.FunctionCall.from_id(call).get(timeout=0)
   except (TimeoutError,modal.exception.TimeoutError,modal.exception.ConnectionError):continue
   except Exception as exc:r={'status':'failed','error':repr(exc)}
   (out/f'{name}.json').write_text(json.dumps(r,indent=2));del pending[name];print(json.dumps(dict(event='completed',run=name,status=r['status'])),flush=True)
  if pending:time.sleep(10)
