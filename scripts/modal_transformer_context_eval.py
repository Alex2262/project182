"""Six existing Transformer context checkpoints on the canonical AR(1) cohort; no training."""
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
    for name in SOURCES:
        image=image.add_local_file(ROOT/'src'/name,remote_path=f'/root/project/src/{name}')
volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
app=modal.App('project182-transformer-context-evaluation')

@app.function(image=image,gpu='A100-80GB',cpu=4,memory=24576,timeout=1800,retries=0,max_containers=2,scaledown_window=2,volumes={'/artifacts':volume})
def baseline_evaluation(config):
    from forecast_matched_baseline_eval import run, run_group
    volume.reload()
    configs=config if isinstance(config,list) else [config]
    for c in configs:
        assert c['modal']['profile']==PROFILE
        for name,sha in c['source_sha256'].items():
            assert hashlib.sha256((Path('/root/project/src')/name).read_bytes()).hexdigest()==sha
    if isinstance(config,list):
        return run_group(configs,Path('/artifacts/forecast_reference_train'),persist=volume.commit)
    return run(config,Path('/artifacts/forecast_reference_train')/config['run_name'],persist=volume.commit)

@app.local_entrypoint()
def main(plan_file:str,action:str='dry-run'):
    personal();p=json.loads(Path(plan_file).read_text())
    assert len(p['configs'])==6 and p['checkpoint_group_size']==3
    assert {(c['training']['lengths'][0], c['training']['seed']) for c in p['configs']} == {(length,seed) for length in (1024,2048,4096) for seed in (185,186)}
    assert p['launcher_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for c in p['configs']:
        assert c['kind']=='matched_baseline_evaluation'
        assert c['model']['family']=='transformer_nope'
        assert c['adapt_eval']['batch_size']==16 and c['adapt_eval']['chunk_length']==2048
        assert c['modal']['gpu']=='A100-80GB' and c['modal']['timeout_seconds']==1800
        assert c['adapt_eval']['test_seed']==93090003 and c['adapt_eval']['test_series']==2048
        assert c['model']['layers']==4 and c['model']['width']==256
        assert c['comparison_protocol']==json.loads((ROOT/'config/evaluation/ar1_comparison_v1.json').read_text())
        for name,sha in c['source_sha256'].items():assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==sha
    if action=='dry-run':print(json.dumps(p,indent=2));return
    assert action=='launch'
    out=ROOT/'outputs/forecast_reference_train_control'/p['batch_name'];out.mkdir(parents=True,exist_ok=False)
    (out/'resolved_plan.json').write_text(json.dumps(p,indent=2));calls={}
    group_size=p.get('checkpoint_group_size',1)
    assert isinstance(group_size,int) and group_size>0
    for i in range(0,len(p['configs']),group_size):
        group=p['configs'][i:i+group_size]
        call=baseline_evaluation.spawn(group if group_size>1 else group[0])
        for c in group:calls[c['run_name']]=call.object_id
        (out/'calls.json').write_text(json.dumps(calls,indent=2))
        print(json.dumps(dict(event='submitted',runs=[c['run_name'] for c in group],call=call.object_id)),flush=True)
