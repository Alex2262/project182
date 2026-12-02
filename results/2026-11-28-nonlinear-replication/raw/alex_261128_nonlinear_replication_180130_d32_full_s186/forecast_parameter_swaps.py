"""Inference-only within-seed recombination of keys and a shared decay scalar."""
import hashlib,time
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_scalar_decay import install_decay
from forecast_component_adapt import prepare_data,digest_parameters
from forecast_fixed512_train import save,tokens_at,emit


def setup():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')


def load_checkpoint(path,sha):
    p=Path(path);assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    return torch.load(p,map_location='cpu',weights_only=False)


@torch.no_grad()
def evaluate_policies(model,data,histories,deadline,batch=8,chunk=4096,progress=None):
    model.eval();n=len(data['values']);pred=np.empty((n,len(histories),2))
    for i in range(0,n,batch):
        if time.monotonic()>deadline:raise TimeoutError('Approved worker time limit approached')
        end=min(n,i+batch);v=data['values'][i:end];cache=None;last=0
        for j,t in enumerate(histories):
            while last<t:
                stop=min(t,last+chunk);y,cache=model(tokens_at(v,last,stop,'cuda'),states=cache,return_state=True);last=stop
            pred[i:end,j,0]=y[:,-1].double().cpu().numpy()
            if t==512:pred[i:end,j,1]=pred[i:end,j,0]
            else:pred[i:end,j,1]=model(tokens_at(v,t-512,t,'cuda'))[:,-1].double().cpu().numpy()
        del cache,y
        if progress is not None and (end%256==0 or end==n):progress(end)
    assert np.isfinite(pred).all()
    return pred


def swap_models(config,parent,adapted):
    """Yield original/adapted K crossed with s=0/learned s; all else identical."""
    base=parent['model'];learned=adapted['model'];scalar=learned['log_decay_scale']
    assert scalar.numel()==1
    for name,v in base.items():
        mapped=name.replace('.attn.A_log','.attn.parametrizations.A_log.original') if name.endswith('.attn.A_log') else name
        if '.attn.k_proj.' not in name:assert torch.equal(v,learned[mapped]),name
    for keys,decay in [(0,0),(1,0),(0,1),(1,1)]:
        model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(base)
        install_decay(model,'all_keys_global_decay')
        with torch.no_grad():
            for name,p in model.named_parameters():
                if keys and '.attn.k_proj.' in name:p.copy_(learned[name])
            model.log_decay_scale.copy_(scalar if decay else torch.zeros_like(scalar))
        model.requires_grad_(False)
        yield f'keys{keys}_decay{decay}',model
        del model;torch.cuda.empty_cache()


def run(config,output,persist=lambda:None):
    setup();output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+config['modal']['work_soft_limit_seconds']
    state=dict(status='starting',config=config,run_name=output.name,completed_variants=[],gpu=torch.cuda.get_device_name())
    save(output/'manifest.json',state);persist()
    try:
        parent=load_checkpoint(config['checkpoint_path'],config['checkpoint_sha256'])
        adapted=load_checkpoint(config['adapted_path'],config['adapted_sha256'])
        assert parent['completed_steps']==2500 and adapted['completed_steps']==1000
        ev=config['evaluation'];hs=ev['histories']
        data=prepare_data(ev['seed'],ev['series'],hs,config['data'])
        np.savez_compressed(output/'reference.npz',oracle=data['oracle'],bayes=data['bayes'],histories=hs)
        state['cohort_sha256']=data['cohort_sha256'];state['decay_multiplier']=float(adapted['model']['log_decay_scale'].exp().item())
        for variant,model in swap_models(config,parent,adapted):
            state.update(status='evaluating',variant=variant);save(output/'manifest.json',state);persist()
            names={n for n,_ in model.named_parameters()};before=digest_parameters(model,names)
            def progress(n):
                state['completed_series']=n;save(output/'manifest.json',state);persist()
            pred=evaluate_policies(model,data,hs,deadline,progress=progress)
            assert digest_parameters(model,names)==before
            np.savez_compressed(output/f'{variant}.npz',prediction=pred)
            state['completed_variants'].append(variant)
            state.setdefault('metrics',{})[variant]=((pred-data['oracle'][...,None])**2).mean(0).tolist()
            emit('swap_complete',run_name=output.name,variant=variant,mse64k=state['metrics'][variant][-1][0])
            save(output/'manifest.json',state);persist()
        state['status']='finished';return state
    except Exception as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start
        for n in config['source_sha256']:(output/n).write_bytes(Path(__file__).with_name(n).read_bytes())
        save(output/'manifest.json',state);persist()
