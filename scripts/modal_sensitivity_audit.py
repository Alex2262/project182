"""One approved personal A100 forward-only sensitivity audit; no retries."""
import hashlib,json,os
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
    for name in SOURCES+['forecast_sensitivity_audit.py']:
        image=image.add_local_file(ROOT/'src'/name,remote_path=f'/root/project/src/{name}')
volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)

if modal.is_local():
    image=image.add_local_dir(ROOT/'results/2026-11-30-cpu-predictor-audit/perturbations',remote_path='/root/audit_inputs/perturbations')
    image=image.add_local_file(ROOT/'results/2026-11-30-cpu-predictor-audit/perturbation_plan.json',remote_path='/root/audit_inputs/perturbation_plan.json')
app=modal.App('project182-sensitivity-audit')
@app.function(image=image,gpu='A100-80GB',cpu=4,memory=24576,timeout=1200,retries=0,max_containers=1,scaledown_window=2,volumes={'/artifacts':volume})
def audit(plan):
    from forecast_sensitivity_audit import run
    assert plan['profile']==PROFILE and plan['status']=='APPROVED'
    volume.reload()
    return run(plan,Path('/artifacts/sensitivity_audit')/plan['batch_name'],persist=volume.commit)
@app.local_entrypoint()
def main(plan_file:str,action:str='dry-run'):
    personal();p=json.loads(Path(plan_file).read_text())
    assert p['status']=='APPROVED' and 1<=len(p['checkpoints'])<=24
    assert p['resources']==dict(gpu='A100-80GB',cpu=4,memory_mib=24576,timeout_seconds=1200,soft_stop_seconds=1140,retries=0,workers=1)
    assert p['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name,sha in p['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==sha
    if action=='dry-run':print(json.dumps(dict(status='validated_no_submission',checkpoints=len(p['checkpoints']),resources=p['resources'])));return
    assert action=='launch'
    d=ROOT/'outputs/forecast_reference_train_control'/p['batch_name'];d.mkdir(parents=True,exist_ok=False)
    (d/'resolved_plan.json').write_text(json.dumps(p,indent=2))
    call=audit.spawn(p);(d/'calls.json').write_text(json.dumps(dict(audit=call.object_id)))
    print(json.dumps(dict(event='submitted',call=call.object_id,batch=p['batch_name'])),flush=True)
