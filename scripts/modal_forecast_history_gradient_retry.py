"""Single approved detached-carry seed-188 retry."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import copy,hashlib,json,os,time
import modal
ROOT=Path(__file__).resolve().parents[1]
PROFILE='alexander-tian'
SOURCES=['forecast_data.py','forecast_reference.py','forecast_fixed512_data.py','forecast_fixed512_train.py','forecast_component_adapt.py','forecast_history_gradient.py','forecast_history_gradient_fast.py']
def personal():
    from modal import config
    assert os.environ.get('MODAL_PROFILE')==config._profile==PROFILE
    assert not any(os.environ.get(k) for k in ['MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID','MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY','MODAL_CONFIG_PATH','MODAL_SERVER_URL'])
if modal.is_local():personal()
image=(modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.10.0',index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('transformers==5.6.2','flash-linear-attention==0.6.0','fla-core==0.6.0','numpy==2.2.6','scipy==1.16.3','PyYAML==6.0.3')
    .pip_install('triton==3.7.1').pip_install('wandb==0.31.1')
    .env({'PYTHONPATH':'/root/project/src','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','FLA_CONV_BACKEND':'triton','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TRITON_CACHE_DIR':'/tmp/reference-benchmark-triton','TRITON_F32_DEFAULT':'ieee'}))
for n in SOURCES:image=image.add_local_file(ROOT/'src'/n,remote_path='/root/project/src/'+n)
volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
app=modal.App('project182-history-gradient-retry')
@app.function(image=image,gpu='A100-80GB',cpu=4,memory=24576,timeout=5400,retries=0,max_containers=1,scaledown_window=2,secrets=[modal.Secret.from_name('project182-wandb')],volumes={'/artifacts':volume})
def experiment(c):
    import torch,tarfile
    from forecast_history_gradient import run
    volume.reload()
    for n,sha in c['source_sha256'].items():assert hashlib.sha256((Path('/root/project/src')/n).read_bytes()).hexdigest()==sha
    archive=Path('/artifacts/reference_compiler_cache')/(torch.cuda.get_device_name().replace(' ','_')+'_triton371.tar.gz')
    if archive.exists():
        with tarfile.open(archive) as f:f.extractall('/tmp/reference-benchmark-triton',filter='data')
    return run(c,Path('/artifacts/forecast_reference_train')/c['run_name'],persist=volume.commit)
@app.local_entrypoint()
def main(plan_file:str, action:str='dry-run'):
    personal();p=json.loads(Path(plan_file).read_text());assert len(p['configs'])==1
    c=p['configs'][0]
    assert c['arm']=='detach' and c['training']['seed']==188
    assert c['adaptation']['steps']==1000 and c['adaptation']['length']==16384
    assert c['modal']['timeout_seconds']==5400 and c['modal']['max_containers']==1
    for n,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest()==sha
    assert p['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if action=='dry-run':print(json.dumps(p,indent=2));return
    assert action=='launch'
    out=ROOT/'outputs/forecast_reference_train_control'/p['batch_name'];out.mkdir(parents=True,exist_ok=False)
    (out/'resolved_plan.json').write_text(json.dumps(p,indent=2))
    call=experiment.spawn(c)
    (out/'calls.json').write_text(json.dumps({c['run_name']:call.object_id},indent=2))
    print(json.dumps(dict(event='submitted',run=c['run_name'],call=call.object_id)),flush=True)
