"""Nonlinear task adapter; optimizer loop copied unchanged from frozen fixed-512 baseline."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import time
import numpy as np
import torch
from forecast_data import transition_tokens
from forecast_reference import ReferenceForecaster
from forecast_fixed512_train import save,emit,scheduled_lr,tokens_at
from forecast_nonlinear_data import FixedTrainingStream


def validation_data(config):
    path=Path(config['evaluation']['dataset_path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==config['evaluation']['dataset_sha256']
    with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    np.testing.assert_array_equal(data['lengths'],config['evaluation']['origins'])
    assert len(data['values'])==config['evaluation']['series']
    return data


@torch.no_grad()
def evaluate(model, data, config, output, step, deadline, persist):
    model.eval()
    ev = config['evaluation']; origins = ev['origins']; n = len(data['values'])
    pred = np.full((n, len(origins), 2), np.nan)
    rows = []
    for j, end in enumerate(origins):
        if time.monotonic() > deadline:
            return {'status':'partial_time_limit', 'completed_origins': origins[:j], 'rows':rows}
        for i in range(0, n, ev.get('batch_size', 8)):
            if time.monotonic() > deadline:
                np.savez_compressed(output/f'partial_predictions_step_{step}.npz', prediction=pred, origins=origins)
                return {'status':'partial_time_limit', 'completed_origins': origins[:j], 'rows':rows}
            stop = min(n, i+ev.get('batch_size', 8))
            vals = data['values'][i:stop]
            pred[i:stop,j,0] = model(tokens_at(vals,0,end,'cuda'))[:,-1].double().cpu().numpy()
            if end <= ev['window']:
                pred[i:stop,j,1] = pred[i:stop,j,0]
            else:
                pred[i:stop,j,1] = model(tokens_at(vals,end-ev['window'],end,'cuda'))[:,-1].double().cpu().numpy()
        if not np.isfinite(pred[:,j]).all():
            raise FloatingPointError('Nonfinite validation prediction')
        err = (pred[:,j]-data['latent_mean'][:,j,None])**2
        gap = (pred[:,j]-data['bayes_mean'][:,j,None])**2
        diff = err[:,1]-err[:,0]
        row = dict(step=step, origin=end, full_error=float(err[:,0].mean()),
                   window_error=float(err[:,1].mean()), window_minus_full=float(diff.mean()),
                   paired_series_se=float(diff.std(ddof=1)/np.sqrt(n)),
                   full_excess_vs_full_bayes=float(gap[:,0].mean()),
                   window_excess_vs_full_bayes=float(gap[:,1].mean()),
                   full_bayes_error=float(((data['bayes_mean'][:,j]-data['latent_mean'][:,j])**2).mean()),
                   window_bayes_error=None)
        rows.append(row)
        np.savez_compressed(output/f'predictions_step_{step}.npz', prediction=pred, origins=origins, policies=ev['policies'])
        save(output/f'metrics_step_{step}.json', {'status':'running', 'rows':rows})
        persist()
        emit('evaluation_origin', run_name=output.name, **row)
    result = {'status':'finished', 'rows':rows, 'full_equals_window_at_training_length':bool(np.array_equal(pred[:,0,0],pred[:,0,1]))}
    save(output/f'metrics_step_{step}.json',result)
    return result


@torch.no_grad()
def quick_validation(model, data, origin):
    model.eval()
    values = data['values']
    predictions = []
    for i in range(0, len(values), 16):
        predictions.extend(model(tokens_at(values[i:i+16],0,origin,'cuda'))[:,-1].float().cpu().tolist())
    predictions = np.asarray(predictions)
    if not np.isfinite(predictions).all():
        raise FloatingPointError('Nonfinite quick-validation prediction')
    error = (predictions-data['latent_mean'][:,0])**2
    model.train()
    return {'origin':origin,'series':len(values),'conditional_mean_mse':float(error.mean()),
            'series_se':float(error.std(ddof=1)/np.sqrt(len(error)))}


def run(config, output, persist=lambda:None):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); deadline=started+config['modal']['work_soft_limit_seconds']
    torch.set_num_threads(config['modal']['cpu'])
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    tr=config['training']; torch.manual_seed(tr['seed'])
    model=ReferenceForecaster(config['model']).cuda().float()
    optimizer=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'],betas=tuple(tr['betas']),eps=tr['eps'],weight_decay=tr['weight_decay'])
    parent_completed=0
    resume_path=None
    if config.get('resume_from'):
        resume_path=Path(config['resume_from'])
        assert hashlib.sha256(resume_path.read_bytes()).hexdigest()==config['resume_sha256']
        saved=torch.load(resume_path,map_location='cpu',weights_only=False)
        parent_completed=saved['completed_steps']
        assert parent_completed==config['resume_step']
        assert saved['config']['model']==config['model'] and saved['config']['training']==config['training']
        assert saved['config']['data']==config['data']
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);del saved
    state=dict(status='starting',run_name=output.name,completed_steps=parent_completed,parent_completed_steps=parent_completed,config=config,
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
        quick_data=validation_data(config)
    stream=FixedTrainingStream(tr['effective_data_seed'], config['data']['dimension'], config['data']['period'], config['data']['noise_std'])
    completed=parent_completed;history=[]
    if resume_path is not None:
        import json,shutil
        for _ in range(parent_completed):stream.batch(tr['batch_size'])
        assert stream.series_consumed==parent_completed*tr['batch_size']
        assert stream.digest.hexdigest()==config['resume_training_data_sha256']
        parent_dir=resume_path.parent
        history=[r for r in json.loads((parent_dir/'training.json').read_text()) if r['step']<=parent_completed]
        state['quick_validation']=[r for r in json.loads((parent_dir/'quick_validation.json').read_text()) if r['step']<=parent_completed]
        save(output/'quick_validation.json',state['quick_validation'])
        for step in tr['checkpoint_steps']:
            if step<=parent_completed:
                source=parent_dir/f'state_step_{step}.pt';target=output/source.name
                shutil.copy2(source,target)
                state.setdefault('checkpoints',{})[str(step)]=hashlib.sha256(target.read_bytes()).hexdigest()
        state.update(series_consumed=stream.series_consumed,training_positions=stream.series_consumed*512,training_data_sha256=stream.digest.hexdigest())
        save(output/'manifest.json',state);persist()
        emit('resume_verified',run_name=output.name,step=parent_completed,training_positions=state['training_positions'])
    training_start=time.monotonic()
    def checkpoint(step):
        path=output/f'state_step_{step}.pt'; tmp=path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),completed_steps=step,total_optimizer_steps=step,config=config),tmp)
        tmp.replace(path)
        state.update(series_consumed=stream.series_consumed, training_positions=stream.series_consumed*512, training_data_sha256=stream.digest.hexdigest())
        state.setdefault('checkpoints',{})[str(step)]=hashlib.sha256(path.read_bytes()).hexdigest()
        save(output/'training.json',history)
        save(output/'manifest.json',state); persist()
    try:
        model.train(); state['status']='training'
        for step in range(parent_completed,tr['steps']):
            if time.monotonic()-started > config['modal']['train_soft_limit_seconds']:
                break
            lr=scheduled_lr(tr,step)
            for group in optimizer.param_groups: group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            length = 512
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
                row=dict(segment_start_step=parent_completed,step=completed,positions=completed*tr['tokens_per_step'],loss=float(loss.detach()),grad_norm=float(grad),length=length,learning_rate=lr,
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
            assert stream.series_consumed == 640000
            assert stream.series_consumed*512 == tr['total_training_tokens']
            if tr.get('expected_training_data_sha256'):
                assert stream.digest.hexdigest() == tr['expected_training_data_sha256']
        state.update(completed_steps=completed,training_elapsed_seconds=time.monotonic()-training_start)
        if str(completed) not in state.get('checkpoints',{}): checkpoint(completed)
        # Evaluate final checkpoint first so the primary result survives the time cap.
        del optimizer
        torch.cuda.empty_cache(); state['status']='evaluating'; save(output/'manifest.json',state); persist()
        data=validation_data(config)
        np.savez_compressed(output/'reference.npz',**{k:v for k,v in data.items() if k!='values'})
        state['evaluations']={}
        for step in sorted(map(int,state['checkpoints']),reverse=True):
            if time.monotonic()>deadline: break
            saved=torch.load(output/f'state_step_{step}.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model']); del saved
            state['evaluations'][str(step)]=evaluate(model,data,config,output,step,deadline,persist)
            save(output/'manifest.json',state);persist()
        state['status']='finished' if completed==tr['steps'] and all(state['evaluations'].get(str(s),{}).get('status')=='finished' for s in tr['checkpoint_steps']) else 'partial_time_limit'
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800],completed_steps=completed)
        raise
    finally:
        state['elapsed_seconds']=time.monotonic()-started
        save(output/'manifest.json',state); save(output/'training.json',history); persist()
        if wb: wb.finish()
