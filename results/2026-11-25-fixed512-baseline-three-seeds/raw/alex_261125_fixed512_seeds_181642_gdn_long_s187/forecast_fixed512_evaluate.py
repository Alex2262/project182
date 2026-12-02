"""Evaluation-only extension of immutable fixed-512 baseline checkpoints."""
from pathlib import Path
import hashlib
import time
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_fixed512_train import validation_data, evaluate, save


def run(config, output, persist=lambda: None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+config['modal']['work_soft_limit_seconds']
    checkpoint=Path(config['checkpoint_path'])
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest==config['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['completed_steps']==2500
    assert saved['config']['model']==config['model']
    assert saved['config']['training']==config['training']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    model=ReferenceForecaster(config['model']).cuda().float()
    model.load_state_dict(saved['model']);del saved
    state=dict(status='evaluating',kind='evaluation_only',run_name=output.name,config=config,
               completed_steps=2500,checkpoint_sha256=digest,model=model.description(),
               confirmation_set_opened=False)
    for name in config['source_sha256']:
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'manifest.json',state);save(output/'resolved_backbone.json',model.backbone.config.to_dict());persist()
    try:
        data=validation_data(config)
        # Same time-major sampler, coefficients, and 16k prefixes as the old cohort.
        parent_ref=checkpoint.parent/'reference.npz'
        with np.load(parent_ref,allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref['theta'],data['theta'])
            np.testing.assert_array_equal(ref['latent_mean'][:,0],data['latent_mean'][:,0])
        np.savez_compressed(output/'reference.npz',**{k:v for k,v in data.items() if k!='values'})
        result=evaluate(model,data,config,output,2500,deadline,persist)
        state['evaluations']={'2500':result};state['status']=result['status']
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800]);raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start
        save(output/'manifest.json',state);persist()
    return state
