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
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_selective_reset.py','forecast_replay_reference.py','forecast_component_adapt.py','forecast_matched_baseline_eval.py','forecast_memory_diagnostics.py','forecast_key_structure.py']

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
app=modal.App('project182-gdn-key-structure')


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=24576,timeout=2700,retries=0,max_containers=3,scaledown_window=2,volumes={'/artifacts':volume})
def experiment(c):
 import torch,tarfile
 from forecast_key_structure import run
 volume.reload()
 for name,sha in c['source_sha256'].items():assert hashlib.sha256((Path('/root/project/src')/name).read_bytes()).hexdigest()==sha
 archive=Path('/artifacts/reference_compiler_cache')/(torch.cuda.get_device_name().replace(' ','_')+'_triton371.tar.gz')
 if archive.exists():
  with tarfile.open(archive) as f:f.extractall('/tmp/reference-benchmark-triton',filter='data')
 return run(c,Path('/artifacts/forecast_reference_train')/c['run_name'],persist=volume.commit)

def make_plan():
 stamp=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('alex_%y%m%d_gdn_key_structure_%H%M%S');configs=[]
 for seed in [185,186,188]:
  checkpoints={}
  for length in [4096,8192,16384]:
   source=ROOT/f'results/2026-11-27-gdn-adaptation-context/raw/alex_261127_gdn_adapt_context_223234_key_alpha_l{length}_s{seed}'
   m=json.loads((source/'manifest.json').read_text());c=m['config'];assert m['status']=='finished'
   checkpoints[f'adapt{length}']=dict(path=f"/artifacts/forecast_reference_train/{c['run_name']}/state_step_1000.pt",sha256=m['checkpoints']['1000'],steps=1000)
  checkpoints={'original':dict(path=c['checkpoint_path'],sha256=c['checkpoint_sha256'],steps=2500),**checkpoints}
  configs.append(dict(run_name=f'{stamp}_s{seed}',seed=seed,model=c['model'],data=c['data'],profile=PROFILE,checkpoints=checkpoints,
   data_seed=93060003,evaluation_series=512,histories=[512,1024,2048,4096,8192,16384,32768,65536],
   soft_limit_seconds=2580,source_sha256={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in SOURCES}))
 return dict(batch_name=stamp,configs=configs,workers=3,gpu='A100-80GB',timeout_seconds=2700,training=False,
  launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

@app.local_entrypoint()
def main(action:str='dry-run',plan_file:str=''):
 personal();p=json.loads(Path(plan_file).read_text()) if plan_file else make_plan()
 assert p['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 assert len(p['configs'])==3 and {c['seed'] for c in p['configs']}=={185,186,188}
 for c in p['configs']:
  assert c['profile']==PROFILE and c['data_seed']==93060003 and c['evaluation_series']==512
  for n,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest()==sha
 if action=='dry-run':print(json.dumps(p,indent=2));return
 assert action=='launch'
 out=ROOT/'outputs/forecast_reference_train_control'/p['batch_name'];out.mkdir(parents=True,exist_ok=False)
 (out/'resolved_plan.json').write_text(json.dumps(p,indent=2)+'\n');calls={}
 for c in p['configs']:
  calls[c['run_name']]=experiment.spawn(c).object_id
  (out/'calls.json').write_text(json.dumps(calls,indent=2)+'\n');print(json.dumps({'event':'submitted','run':c['run_name']}),flush=True)
 pending=dict(calls)
 while pending:
  for name,call in list(pending.items()):
   try:r=modal.FunctionCall.from_id(call).get(timeout=0)
   except (TimeoutError,modal.exception.TimeoutError):continue
   except modal.exception.ConnectionError:continue
   except Exception as exc:r={'status':'failed','error':repr(exc)}
   (out/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n');del pending[name];print(json.dumps({'event':'completed','run':name,'status':r['status']}),flush=True)
  if pending:time.sleep(10)
