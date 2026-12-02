"""Fixed-budget nonlinear baselines, adaptations, and frozen parameter recombinations."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_nonlinear_data import sample_streams,references,FixedTrainingStream
from forecast_fixed512_train import save,emit,scheduled_lr,tokens_at
from forecast_data import transition_tokens
from forecast_component_adapt import digest_parameters
from forecast_scalar_decay import install_decay
from forecast_parameter_swaps import setup,load_checkpoint,evaluate_policies,swap_models

HISTORIES=[512,1024,2048,4096,8192,16384,32768,65536]


def prepare(config,root,persist=lambda:None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);d=config['dimension'];start=time.monotonic()
    manifest=dict(status='preparing',dimension=d,files={})
    for label,seed,n in [('validation',93070001,512),('test',93070003,2048)]:
        vpath=root/f'd{d}_{label}_values.npy';rpath=root/f'd{d}_{label}_reference.npz'
        data=sample_streams(seed,n,65536,d)
        ref=references(data['values'],data['weights'],HISTORIES)
        np.save(vpath,data['values'])
        np.savez_compressed(rpath,oracle=ref['oracle_mean'],bayes=ref['bayes_mean'],posterior_risk=ref['posterior_risk'],effective_dimension=ref['effective_dimension'],weights=data['weights'],histories=HISTORIES)
        for p in [vpath,rpath]:manifest['files'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        # Direct posterior solve and sequential Gaussian updating must agree.
        y=data['values'][:4,:513];w=data['weights'][:4]
        from forecast_nonlinear_data import features
        cov=np.broadcast_to(np.eye(d),(4,d,d)).copy();mean=np.zeros((4,d))
        for t in range(512):
            f=features(y[:,t],d);cf=np.einsum('bij,bj->bi',cov,f);den=.25+(f*cf).sum(1)
            gain=cf/den[:,None];mean+=gain*(y[:,t+1]-(mean*f).sum(1))[:,None]
            cov-=np.einsum('bi,bj->bij',cf,cf)/den[:,None,None]
        q=features(y[:,512],d);np.testing.assert_allclose((mean*q).sum(1),ref['bayes_mean'][:4,0],rtol=1e-9,atol=1e-9)
        del data,ref;save(root/f'd{d}_manifest.json',manifest);persist()
        emit('cohort_prepared',dimension=d,cohort=label,seconds=time.monotonic()-start)
    manifest.update(status='finished',elapsed_seconds=time.monotonic()-start)
    save(root/f'd{d}_manifest.json',manifest);persist();return manifest


def dataset(config,label):
    root=Path(config['dataset_root']);d=config['data']['dimension']
    m=json.loads((root/f'd{d}_manifest.json').read_text());assert m['status']=='finished'
    rp=root/f'd{d}_{label}_reference.npz';vp=root/f'd{d}_{label}_values.npy'
    assert hashlib.sha256(rp.read_bytes()).hexdigest()==m['files'][rp.name]
    assert hashlib.sha256(vp.read_bytes()).hexdigest()==m['files'][vp.name]
    out=dict(np.load(rp));out['values']=np.load(vp,mmap_mode='r');out['cohort_sha256']=m['files'][vp.name]
    return out


def run(config,output,persist=lambda:None):
    setup();output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+config['modal']['work_soft_limit_seconds'];arm=config['arm'];seed=config['training']['seed']
    torch.manual_seed(seed);model=ReferenceForecaster(config['model']).cuda().float();parent=None
    if config.get('checkpoint_path'):
        parent=load_checkpoint(config['checkpoint_path'],config['checkpoint_sha256']);assert parent['completed_steps']==2500
        assert parent['config']['model']==config['model'];model.load_state_dict(parent['model'])
    if arm=='keys_scalar':install_decay(model,'all_keys_global_decay')
    names=[];frozen=[]
    for name,p in model.named_parameters():
        use=arm in ['baseline4k','full'] or (arm in ['keys','keys_scalar'] and '.attn.k_proj.' in name) or (arm=='keys_scalar' and name=='log_decay_scale')
        p.requires_grad_(use);(names if use else frozen).append(name)
    if arm in ['keys','keys_scalar']:
        assert len(names)==(5 if arm=='keys_scalar' else 4)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==262144+(arm=='keys_scalar')
    before=digest_parameters(model,set(frozen));state=dict(status='starting',config=config,run_name=output.name,completed_steps=0,
        trainable_names=names,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),frozen_sha256_before=before,gpu=torch.cuda.get_device_name(),validation={},test={})
    history=[];wb=None
    for n in config['source_sha256']:(output/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    save(output/'manifest.json',state);persist()
    def score(label,step,model=model):
        data=dataset(config,label)
        if not (output/f'{label}_reference.npz').exists():
            np.savez_compressed(output/f'{label}_reference.npz',**{k:v for k,v in data.items() if k not in ['values','cohort_sha256']})
        state[label+'_cohort_sha256']=data['cohort_sha256'];state.update(status=f'{label}_evaluation',evaluating_step=step)
        save(output/'manifest.json',state);persist()
        def progress(n):
            state['evaluation_series']=n;save(output/'manifest.json',state);persist()
        p=evaluate_policies(model,data,HISTORIES,deadline,progress=progress)
        np.savez_compressed(output/f'{label}_step_{step}.npz',prediction=p)
        state[label][str(step)]=((p-data['oracle'][...,None])**2).mean(0).tolist()
        emit('nonlinear_evaluation',run_name=output.name,cohort=label,step=step,mse64k=state[label][str(step)][-1][0])
        save(output/'manifest.json',state);persist();return p
    try:
        import wandb
        try:
            if wandb.Api(timeout=15).viewer.username!='alexander-tian':raise PermissionError('Personal W&B identity mismatch')
            wb=wandb.init(entity='alexander-tian-ucb',project='project182',id=output.name,name=output.name,config=config,dir='/tmp',settings=wandb.Settings(init_timeout=30,disable_git=True,save_code=False))
        except PermissionError:raise
        except Exception as exc:state['wandb_warning']=type(exc).__name__
        if arm=='transformer_eval':
            score('test',2500);state['status']='finished';return state
        tr=config['recipe'];params=[p for p in model.parameters() if p.requires_grad]
        groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n!='log_decay_scale'],lr=tr['learning_rate'],lr_scale=1.)]
        if arm=='keys_scalar':groups.append(dict(params=[model.log_decay_scale],lr=tr['scalar_learning_rate'],lr_scale=tr['scalar_learning_rate']/tr['learning_rate']))
        optimizer=torch.optim.Adam(groups,betas=(.9,.999),eps=1e-8,weight_decay=0.)
        score('validation',0)
        if parent is not None:score('test',0)
        stream=FixedTrainingStream(tr['data_seed'],config['data']['dimension'],length=tr['length'])
        train_start=time.monotonic()
        for step in range(tr['steps']):
            if time.monotonic()>deadline:raise TimeoutError('Approved training limit approached')
            model.train();lr=scheduled_lr(tr,step)
            for g in optimizer.param_groups:g['lr']=lr*g['lr_scale']
            optimizer.zero_grad(set_to_none=True);data=stream.batch(tr['batch_size']);total_loss=0.
            for lo in range(0,tr['batch_size'],tr['microbatch_size']):
                v=data['values'][lo:lo+tr['microbatch_size']]
                x=torch.as_tensor(transition_tokens(v),device='cuda',dtype=torch.float32);y=torch.as_tensor(v[:,2:],device='cuda',dtype=torch.float32)
                pred=model(x);loss=(pred-y).square().mean();assert torch.isfinite(loss)
                weight=len(v)/tr['batch_size'];(loss*weight).backward();total_loss+=float(loss.detach())*weight
            grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();done=step+1
            row=dict(step=done,positions=done*tr['tokens_per_step'],loss=total_loss,learning_rate=lr,grad_norm=float(grad),seconds=time.monotonic()-train_start)
            if arm=='keys_scalar':row['decay_multiplier']=float(model.log_decay_scale.detach().exp().item())
            history.append(row);state.update(status='training',completed_steps=done,training_positions=done*tr['tokens_per_step'])
            if wb:wb.log({'train/'+k:v for k,v in row.items()},step=done)
            if done==1 or done%25==0:
                save(output/'training.json',history);save(output/'manifest.json',state);persist();emit('nonlinear_training',run_name=output.name,**row)
            if done in tr['checkpoint_steps']:
                path=output/f'state_step_{done}.pt';tmp=path.with_suffix('.tmp')
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),completed_steps=done,config=config),tmp);tmp.replace(path)
                state.setdefault('checkpoints',{})[str(done)]=hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest_parameters(model,set(frozen))==before
                save(output/'manifest.json',state);persist();score('validation',done)
        assert stream.series_consumed*tr['length']==tr['total_training_tokens']
        state.update(training_data_sha256=stream.digest.hexdigest(),frozen_sha256_after=digest_parameters(model,set(frozen)))
        assert state['frozen_sha256_after']==before
        del optimizer,x,y,pred,loss;torch.cuda.empty_cache()
        final_pred=score('test',tr['steps'])
        if arm=='keys_scalar':
            state['decay_multiplier']=float(model.log_decay_scale.detach().exp().item())
            adapted=dict(model={n:v.detach().cpu().clone() for n,v in model.state_dict().items()})
            del model;torch.cuda.empty_cache();data=dataset(config,'test');state['swaps']={}
            for variant,swapped in swap_models(config,parent,adapted):
                if variant=='keys0_decay0':p=np.load(output/'test_step_0.npz')['prediction']
                elif variant=='keys1_decay1':p=final_pred
                else:p=evaluate_policies(swapped,data,HISTORIES,deadline)
                np.savez_compressed(output/f'swap_{variant}.npz',prediction=p)
                state['swaps'][variant]=((p-data['oracle'][...,None])**2).mean(0).tolist()
                save(output/'manifest.json',state);persist()
        state['status']='finished';return state
    except Exception as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start
        save(output/'manifest.json',state);save(output/'training.json',history);persist()
        if wb:wb.finish()
