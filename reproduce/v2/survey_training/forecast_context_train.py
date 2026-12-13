"""Fixed-context AR(1) sweep using the fixed-512 optimizer and evaluation protocol."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import time
import numpy as np
import torch
from forecast_data import sample_streams, transition_tokens
from forecast_reference import ReferenceForecaster
from forecast_fixed512_data import FixedTrainingStream
from forecast_fixed512_train import save, emit, scheduled_lr, quick_validation, validation_data, evaluate, precision_audit

def run(config, output, persist=lambda:None):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); deadline=started+config['modal']['work_soft_limit_seconds']
    torch.set_num_threads(config['modal']['cpu'])
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    tr=config['training']; torch.manual_seed(tr['seed'])
    assert len(tr['lengths']) == 1
    length = tr['lengths'][0]
    assert tr['tokens_per_step'] == length * tr['batch_size']
    assert tr['steps'] * tr['tokens_per_step'] == tr['total_training_tokens']
    model=ReferenceForecaster(config['model']).cuda().float()
    optimizer=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'],betas=tuple(tr['betas']),eps=tr['eps'],weight_decay=tr['weight_decay'])
    parent_completed=0
    if config.get('resume_from'):
        parent=Path(config['resume_from'])
        assert hashlib.sha256(parent.read_bytes()).hexdigest()==config['resume_sha256']
        saved=torch.load(parent,map_location='cpu',weights_only=False)
        assert saved['completed_steps']==40000 and saved['config']['model']==config['model']
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        parent_completed=saved['completed_steps'];del saved
    state=dict(status='starting',run_name=output.name,completed_steps=0,parent_completed_steps=parent_completed,config=config,
               model=model.description(),gpu=torch.cuda.get_device_name(),
               versions={n:importlib.metadata.version(n) for n in ['torch','transformers','fla-core','triton']},
               triton_f32_default=os.environ.get('TRITON_F32_DEFAULT'),confirmation_set_opened=False)
    save(output/'manifest.json',state)
    save(output/'resolved_backbone.json',model.backbone.config.to_dict())
    for filename in config['source_sha256']:
        (output/filename).write_bytes(Path(__file__).with_name(filename).read_bytes())
    persist()
    wb=None
    try:
        import wandb
        # Explicit entity and personal secret; never inherit an ambient entity.
        user=wandb.Api(timeout=15).viewer.username
        if user != config['wandb']['username']:
            raise PermissionError('W&B account does not match the personal workspace')
        wb=wandb.init(entity=config['wandb']['entity'],project=config['wandb']['project'],
                      name=output.name,id=output.name,config=config,dir='/tmp',
                      tags=[f"forecast-reference-{config['model']['layers']}x{config['model']['width']}",config['arm'],config['model']['family']],
                      settings=wandb.Settings(init_timeout=30,disable_git=True,save_code=False))
        state['wandb_url']=wb.url
    except PermissionError: raise
    except Exception as exc:
        state['wandb_warning']=type(exc).__name__+'; local metrics remain authoritative'
        emit('wandb_unavailable',run_name=output.name,error_type=type(exc).__name__)
    quick_data=None
    if config['evaluation'].get('during_training_every'):
        ev=config['evaluation']; quick_data=sample_streams(ev['seed'],ev['series'],512,config['data']['bound'],config['data']['noise_std'])
    stream=FixedTrainingStream(tr['effective_data_seed'], length, config['data']['bound'], config['data']['noise_std'])
    completed=0; history=[]; training_start=time.monotonic()
    def checkpoint(step):
        path=output/f'state_step_{step}.pt'; tmp=path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),completed_steps=step,total_optimizer_steps=parent_completed+step,config=config),tmp)
        tmp.replace(path)
        state.update(series_consumed=stream.series_consumed, training_positions=stream.series_consumed*length, training_data_sha256=stream.digest.hexdigest())
        state.setdefault('checkpoints',{})[str(step)]=hashlib.sha256(path.read_bytes()).hexdigest()
        save(output/'training.json',history)
        save(output/'manifest.json',state); persist()
    try:
        model.train(); state['status']='training'
        for step in range(tr['steps']):
            if time.monotonic()-started > config['modal']['train_soft_limit_seconds']:
                break
            lr=scheduled_lr(tr,step)
            for group in optimizer.param_groups: group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            data = stream.batch(tr['batch_size'])
            accumulated_loss = torch.zeros((), device='cuda')
            for offset in range(0, tr['batch_size'], tr['microbatch_size']):
                values = data['values'][offset:offset+tr['microbatch_size']]
                x = torch.as_tensor(transition_tokens(values),dtype=torch.float32,device='cuda')
                y = torch.as_tensor(values[:,2:],dtype=torch.float32,device='cuda')
                micro_loss = (model(x)-y).square().mean()
                if not torch.isfinite(micro_loss):
                    raise FloatingPointError('Nonfinite training loss')
                weight = len(values)/tr['batch_size']
                (micro_loss*weight).backward()
                accumulated_loss += micro_loss.detach()*weight
            loss = accumulated_loss
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),tr['grad_clip'],error_if_nonfinite=True)
            optimizer.step(); completed=step+1
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            if completed==1 or completed%tr['log_every']==0:
                row=dict(step=completed,positions=completed*tr['tokens_per_step'],loss=float(loss.detach()),grad_norm=float(grad),length=length,learning_rate=lr,
                         elapsed_seconds=time.monotonic()-training_start)
                history.append(row); state.update(completed_steps=completed,training_elapsed_seconds=row['elapsed_seconds'])
                if wb: wb.log({'train/'+k:v for k,v in row.items()},step=completed)
                if completed==1 or completed%500==0:
                    save(output/'training.json',history); save(output/'manifest.json',state)
                    persist(); emit('training_progress',run_name=output.name,**row)
            if completed in tr['checkpoint_steps']: checkpoint(completed)
            if quick_data is not None and (completed%config['evaluation']['during_training_every']==0 or completed==tr['steps']):
                q=quick_validation(model,quick_data,512);q['step']=completed;q['learning_rate']=lr
                state.setdefault('quick_validation',[]).append(q)
                save(output/'quick_validation.json',state['quick_validation']);save(output/'manifest.json',state);persist()
                emit('quick_validation',run_name=output.name,**q)
                if wb: wb.log({'validation_512/'+k:v for k,v in q.items()},step=completed)
        if completed == tr['steps']:
            assert stream.series_consumed == tr['series_per_run']
            assert stream.series_consumed*length == tr['total_training_tokens']
            if tr.get('expected_training_data_sha256'):
                assert stream.digest.hexdigest() == tr['expected_training_data_sha256']
        state.update(completed_steps=completed,training_elapsed_seconds=time.monotonic()-training_start)
        if str(completed) not in state.get('checkpoints',{}): checkpoint(completed)
        if config.get('training_only', False):
            state['status'] = 'finished' if completed == tr['steps'] else 'partial_time_limit'
            return state
        # Evaluate final checkpoint first so the primary result survives the time cap.
        del optimizer, x, y, loss, grad
        torch.cuda.empty_cache(); state['status']='evaluating'; save(output/'manifest.json',state); persist()
        data=validation_data(config)
        np.savez_compressed(output/'reference.npz',**{k:v for k,v in data.items() if k!='values'})
        state['evaluations']={}
        for step in sorted(map(int,state['checkpoints']),reverse=True):
            if time.monotonic()>deadline: break
            saved=torch.load(output/f'state_step_{step}.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model']); del saved
            eval_config = config
            eval_data = data
            if step != tr['steps']:
                import copy
                eval_config = copy.deepcopy(config)
                eval_config['evaluation']['origins'] = config['evaluation'].get('checkpoint_origins', config['evaluation']['origins'])
                indices = [config['evaluation']['origins'].index(h) for h in eval_config['evaluation']['origins']]
                eval_data = {k:(v[:,indices] if isinstance(v,np.ndarray) and v.ndim==2 and v.shape[1]==len(config['evaluation']['origins']) else v) for k,v in data.items()}
            state['evaluations'][str(step)]=evaluate(model,eval_data,eval_config,output,step,deadline,persist)
            save(output/'manifest.json',state);persist()
        state['status']='finished' if completed==tr['steps'] and all(state['evaluations'].get(str(s),{}).get('status')=='finished' for s in tr['checkpoint_steps']) else 'partial_time_limit'
        # Only two primary-seed workers compile the precision diagnostics.
        if config['evaluation'].get('precision_audit_enabled',True) and config['arm']==config['evaluation'].get('precision_audit_arm','main') and tr['seed']==config['evaluation']['precision_audit_seed'] and time.monotonic()<deadline-180:
            saved=torch.load(output/f'state_step_{completed}.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model']);del saved
            state['precision_audit']=precision_audit(model,data,config,output,deadline)
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800],completed_steps=completed)
        raise
    finally:
        state['elapsed_seconds']=time.monotonic()-started
        save(output/'manifest.json',state); save(output/'training.json',history); persist()
        if wb: wb.finish()
