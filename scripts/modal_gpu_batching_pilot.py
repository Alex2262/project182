"""Exactly two approved, bounded personal-GPU pilots; no automatic retries."""
import hashlib
import json
import os
import time
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
PROFILE='alexander-tian'
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_selective_reset.py','forecast_replay_reference.py','forecast_component_adapt.py','forecast_eval_stream.py','forecast_matched_baseline_eval.py']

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
if modal.is_local():
    for name in SOURCES+['forecast_gpu_pilot.py']:
        image=image.add_local_file(ROOT/'src'/name,remote_path=f'/root/project/src/{name}')
volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
app=modal.App('project182-gpu-batching-pilot')
options=dict(image=image,cpu=4,memory=24576,timeout=900,retries=0,max_containers=1,
             scaledown_window=2,volumes={'/artifacts':volume})

def execute(plan,gpu):
    started=time.monotonic()
    from forecast_gpu_pilot import run
    assert plan['profile']==PROFILE and plan['status']=='APPROVED'
    volume.reload()
    return run(plan,gpu,Path('/artifacts/gpu_batching_pilot')/plan['batch_name']/gpu,
               persist=volume.commit,started=started)

@app.function(gpu='H100',**options)
def h100(plan):return execute(plan,'H100')

@app.function(gpu='A100-80GB',**options)
def a100(plan):return execute(plan,'A100-80GB')

@app.local_entrypoint()
def main(plan_file:str,action:str='dry-run'):
    personal();plan=json.loads(Path(plan_file).read_text())
    assert plan['status']=='APPROVED'
    assert plan['resources']==dict(cpu=4,memory_mib=24576,timeout_seconds=900,soft_stop_seconds=840,retries=0,scaledown_window_seconds=2)
    assert plan['workers']==[dict(gpu='H100',count=1),dict(gpu='A100-80GB',count=1)]
    assert plan['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name,sha in plan['source_sha256'].items():
        assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==sha
    if action=='dry-run':
        print(json.dumps(dict(status='validated_no_submission',batch=plan['batch_name'],workers=plan['workers'],resources=plan['resources'])));return
    assert action=='launch'
    out=ROOT/'outputs/forecast_reference_train_control'/plan['batch_name']
    out.mkdir(parents=True,exist_ok=False)
    (out/'resolved_plan.json').write_text(json.dumps(plan,indent=2))
    calls={}
    for gpu,fn in [('H100',h100),('A100-80GB',a100)]:
        call=fn.spawn(plan);calls[gpu]=call.object_id
        (out/'calls.json').write_text(json.dumps(calls,indent=2))
        print(json.dumps(dict(event='submitted',gpu=gpu,call=call.object_id)),flush=True)
