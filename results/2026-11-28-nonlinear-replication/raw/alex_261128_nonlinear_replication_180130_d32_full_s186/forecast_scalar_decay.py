"""Approved scalar decay adaptations. Shared offsets to A_log implement alpha ** exp(s)."""
import hashlib
import importlib.metadata
import math
import time
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_data import sample_streams, posterior_moments, transition_tokens
from forecast_fixed512_data import FixedTrainingStream
from forecast_fixed512_train import save, emit, scheduled_lr, tokens_at

ARMS=('query','memory_output','final_mlp','update_gates','full','key','value','query_key','query_value','key_value','query_key_value','joint_readout')
PRESERVE=('query','memory_output','final_mlp','joint_readout')


class DecayOffset(torch.nn.Module):
    def __init__(self, shared, layer):
        super().__init__()
        object.__setattr__(self, '_shared', shared)
        self.layer = layer
    def forward(self, original):
        offset = self._shared[0] if self._shared.numel() == 1 else self._shared[self.layer]
        return original + offset


def install_decay(model, arm):
    from torch.nn.utils import parametrize
    shape = (4, 4) if arm == 'all_keys_head_decay' else (1,)
    model.register_parameter('log_decay_scale', torch.nn.Parameter(torch.zeros(shape, device='cuda')))
    for layer, block in enumerate(model.backbone.layers):
        parametrize.register_parametrization(block.attn, 'A_log', DecayOffset(model.log_decay_scale, layer))
    assert torch.count_nonzero(model.log_decay_scale) == 0


def trainable_name(name, arm):
    assert arm in ['all_global_decay', 'all_keys_global_decay', 'all_keys_head_decay']
    return name == 'log_decay_scale' or (arm != 'all_global_decay' and '.attn.k_proj.' in name)


def digest_parameters(model,names):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if name in names:h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare_data(seed,n,lengths,data_config):
    data=sample_streams(seed,n,max(lengths),data_config['bound'],data_config['noise_std'])
    values=data['values'];query=values[:,lengths].copy();bayes=np.empty_like(query)
    sx=np.zeros(n);sy=np.zeros(n);last=0
    for j,t in enumerate(lengths):
        x,y=values[:,last:t],values[:,last+1:t+1]
        sx+=(x*x).sum(1);sy+=(x*y).sum(1)
        mean,_=posterior_moments(sx,sy,data_config['bound'],data_config['noise_std'])
        bayes[:,j]=mean*query[:,j];last=t
    data.update(query=query,bayes=bayes,oracle=data['theta'][:,None]*query)
    data['cohort_sha256']=hashlib.sha256(data['theta'].tobytes()+query.tobytes()).hexdigest()
    return data


@torch.no_grad()
def evaluate(model,data,lengths,batch,chunk,deadline,baseline_states=None,arm=None):
    model.eval();values=data['values'];n=len(values)
    prediction=np.empty((n,len(lengths)));states={};checks=[]
    for i in range(0,n,batch):
        if time.monotonic()>deadline:raise TimeoutError('Approved worker time limit approached during evaluation')
        end=min(n,i+batch);cache=None;last=0
        for j,t in enumerate(lengths):
            while last<t:
                stop=min(t,last+chunk)
                pred,cache=model(tokens_at(values[i:end],last,stop,'cuda'),states=cache,return_state=True)
                last=stop
            prediction[i:end,j]=pred[:,-1].double().cpu().numpy()
            if i==0 and arm is not None:
                z=np.stack([c['recurrent_state'].float().cpu().numpy() for c in cache.to_legacy_cache()],axis=1)
                states[t]=z
                if baseline_states is not None:
                    base=baseline_states[t]
                    diffs=np.max(np.abs(z-base),axis=(0,2,3,4))
                    same=[bool(np.array_equal(z[:,k],base[:,k])) for k in range(4)]
                    checks.append(dict(history=t,series=len(z),layers_bitwise_equal=same,max_abs_by_layer=diffs.tolist(),
                        recurrent_sha256=hashlib.sha256(z.tobytes()).hexdigest(),baseline_sha256=hashlib.sha256(base.tobytes()).hexdigest()))
                    if arm=='all_joint_readout':assert same[0],'All-layer readout adaptation changed the first recurrent matrix'
                    if arm in PRESERVE:assert all(same),f'{arm} changed a recurrent matrix at history {t}: {diffs}'
                    if arm not in PRESERVE and arm!='full' and not arm.startswith('all_'):assert all(same[:3]),'Final-layer adaptation changed lower-layer matrices'
        del cache,pred
    assert np.isfinite(prediction).all()
    metrics=[dict(history=t,oracle_mse=float(np.mean((prediction[:,j]-data['oracle'][:,j])**2)),
                  bayes_distance=float(np.mean((prediction[:,j]-data['bayes'][:,j])**2)),
                  bayes_mse=float(np.mean((data['bayes'][:,j]-data['oracle'][:,j])**2))) for j,t in enumerate(lengths)]
    return prediction,metrics,states,checks


@torch.no_grad()
def gate_profile(model,data,lengths,batch,chunk,expected):
    """Read-only gate distributions on the first evaluation batch; same streaming path."""
    from fla.ops.gated_delta_rule.gate import naive_gdn_gate
    from fla.ops.common.gate import fused_beta_sigmoid
    records=[];handles=[];position=[0,0]
    def hook(layer,attn,kind):
        def record(module,args,raw):
            with torch.autocast('cuda',enabled=False):
                value=naive_gdn_gate(raw.detach(),attn.A_log,attn.dt_bias) if kind=='alpha' else fused_beta_sigmoid(raw.detach())
                values={'alpha':value.exp(),'neg_log_alpha':-value} if kind=='alpha' else {'beta':value}
                for metric,v in values.items():
                    flat=v.float().reshape(-1,v.shape[-1])
                    records.append(dict(layer=layer,metric=metric,start=position[0],end=position[1],
                        mean=flat.mean(0).cpu().tolist(),quantiles=torch.quantile(flat,torch.tensor([.1,.5,.9],device=flat.device),dim=0).cpu().tolist()))
        return record
    for layer,block in enumerate(model.backbone.layers):
        attn=block.attn;assert not attn.allow_neg_eigval
        handles.append(attn.a_proj.register_forward_hook(hook(layer,attn,'alpha')))
        handles.append(attn.b_proj.register_forward_hook(hook(layer,attn,'beta')))
    pred=np.empty((batch,len(lengths)));cache=None;last=0
    try:
        model.eval()
        for j,t in enumerate(lengths):
            while last<t:
                stop=min(t,last+chunk);position[:]=[last,stop]
                y,cache=model(tokens_at(data['values'][:batch],last,stop,'cuda'),states=cache,return_state=True);last=stop
            pred[:,j]=y[:,-1].double().cpu().numpy()
        np.testing.assert_array_equal(pred,expected[:batch])
    finally:
        for handle in handles:handle.remove()
    return dict(series=batch,cohort_sha256=data['cohort_sha256'],instrumentation_max_abs_difference=0.,records=records)


def run(config,output,persist=lambda:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+config['modal']['work_soft_limit_seconds']
    tr=config['adaptation'];ev=config['adapt_eval'];arm=config['arm']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest');torch.manual_seed(config['training']['seed'])
    parent=Path(config['checkpoint_path']);assert hashlib.sha256(parent.read_bytes()).hexdigest()==config['checkpoint_sha256']
    old=torch.load(parent,map_location='cpu',weights_only=False)
    resume_step=int(config.get('resume_adaptation_step',0))
    assert old['completed_steps']==(resume_step or 2500) and old['config']['model']==config['model']
    assert config['training']['lengths']==[512]
    model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(old['model'])
    install_decay(model, arm)
    train_names=[];frozen_names=[]
    for name,p in model.named_parameters():
        p.requires_grad_(trainable_name(name,arm))
        (train_names if p.requires_grad else frozen_names).append(name)
    assert train_names
    if 'expected_trainable_names' in config:assert sorted(train_names)==config['expected_trainable_names']
    if arm!='full':assert not any(x.startswith('output.') for x in train_names)
    params=[p for p in model.parameters() if p.requires_grad]
    frozen_before=digest_parameters(model,set(frozen_names))
    train_before=digest_parameters(model,set(train_names))
    groups=[dict(params=[model.log_decay_scale], lr_multiplier=tr['scalar_learning_rate']/tr['learning_rate'])]
    key_params=[p for name,p in model.named_parameters() if p.requires_grad and name!='log_decay_scale']
    if key_params:groups.append(dict(params=key_params,lr_multiplier=1.))
    optimizer=torch.optim.Adam(groups,lr=tr['learning_rate'],betas=tuple(tr['betas']),eps=tr['eps'],weight_decay=0.)
    if resume_step:
        assert old['config']['arm']==arm
        optimizer.load_state_dict(old['optimizer'])
        restored=optimizer.state_dict()
        assert restored['param_groups']==old['optimizer']['param_groups']
        for key,values in old['optimizer']['state'].items():
            for field,value in values.items():
                actual=restored['state'][key][field]
                assert torch.equal(actual.cpu(),value.cpu()) if torch.is_tensor(value) else actual==value
        assert train_before==config['resume_trainable_sha256'] and frozen_before==config['resume_frozen_sha256']
    del old
    state=dict(status='starting',run_name=output.name,config=config,completed_steps=resume_step,
        trainable_parameters=sum(p.numel() for p in params),trainable_names=train_names,
        frozen_parameter_sha256_before=frozen_before,trainable_parameter_sha256_before=train_before,
        fresh_optimizer=not bool(resume_step),optimizer_restored=bool(resume_step),initial_adaptation_step=resume_step,gpu=torch.cuda.get_device_name(),
        versions={k:importlib.metadata.version(k) for k in ['torch','transformers','fla-core','triton']})
    history=[];wb=None
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'manifest.json',state);persist()
    try:
        import wandb
        if wandb.Api(timeout=15).viewer.username!=config['wandb']['username']:raise PermissionError('Personal W&B identity mismatch')
        wb=wandb.init(entity=config['wandb']['entity'],project=config['wandb']['project'],name=output.name,id=output.name,
            config=config,dir='/tmp',tags=['gdn-component-adapt',arm],settings=wandb.Settings(init_timeout=30,disable_git=True,save_code=False))
        state['wandb_url']=wb.url
    except PermissionError:raise
    except Exception as exc:state['wandb_warning']=type(exc).__name__+'; saved metrics remain authoritative'
    try:
        lengths=ev['histories']
        validation=prepare_data(ev['validation_seed'],ev['validation_series'],lengths,config['data'])
        test=prepare_data(ev['test_seed'],ev['test_series'],lengths,config['data'])
        for label,d in [('validation',validation),('test',test)]:
            np.savez_compressed(output/f'{label}_reference.npz',theta=d['theta'],query=d['query'],bayes=d['bayes'],oracle=d['oracle'],histories=lengths)
            state[label+'_cohort_sha256']=d['cohort_sha256']
        state['status']='baseline_evaluation';save(output/'manifest.json',state);persist()
        preds,metrics,base_states,_=evaluate(model,validation,lengths,ev['batch_size'],ev['chunk_length'],deadline,arm=arm)
        np.savez_compressed(output/f'validation_step_{resume_step}.npz',prediction=preds)
        state['validation']={str(resume_step):metrics};state['memory_checks']={}
        # Parent predictions on the final test cohort are a fixed comparison,
        # never used for optimization, learning-rate choice or checkpoint choice.
        preds,metrics,_,_=evaluate(model,test,lengths,ev['batch_size'],ev['chunk_length'],deadline)
        np.savez_compressed(output/f'test_step_{resume_step}.npz',prediction=preds);state['test']={str(resume_step):metrics}
        if config.get('gate_profile'):state['gate_profiles']={'before':gate_profile(model,test,lengths,ev['batch_size'],ev['chunk_length'],preds)}
        save(output/'manifest.json',state);persist();emit('adapt_baseline_ready',run_name=output.name,seconds=time.monotonic()-start)
        stream=FixedTrainingStream(tr['data_seed'],tr['length'],config['data']['bound'],config['data']['noise_std'])
        if resume_step:
            for _ in range(resume_step):stream.batch(tr['batch_size'])
            assert stream.digest.hexdigest()==config['resume_training_data_sha256']
            state['verified_consumed_prefix_sha256']=stream.digest.hexdigest()
        train_start=time.monotonic()
        for step in range(resume_step,tr['steps']):
            if time.monotonic()>deadline:raise TimeoutError('Approved worker time limit approached during training')
            model.train();lr=tr['learning_rate'] if tr['schedule']=='constant' else scheduled_lr(tr,step)
            for group in optimizer.param_groups:group['lr']=lr*group['lr_multiplier']
            optimizer.zero_grad(set_to_none=True)
            data=stream.batch(tr['batch_size']);loss_value=0.
            for offset in range(0,tr['batch_size'],tr['microbatch_size']):
                v=data['values'][offset:offset+tr['microbatch_size']]
                x=torch.as_tensor(transition_tokens(v),device='cuda',dtype=torch.float32)
                y=torch.as_tensor(v[:,2:],device='cuda',dtype=torch.float32)
                pred=model(x);loss=(pred-y).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite adaptation loss')
                scale=len(v)/tr['batch_size'];(loss*scale).backward();loss_value+=float(loss.detach())*scale
            grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            assert model.log_decay_scale.grad is not None and torch.isfinite(model.log_decay_scale.grad).all()
            optimizer.step();completed=step+1
            state['decay_multipliers']=model.log_decay_scale.detach().exp().cpu().tolist()
            history.append(dict(step=completed,positions=completed*tr['tokens_per_step'],loss=loss_value,learning_rate=lr,grad_norm=float(grad),decay_multipliers=model.log_decay_scale.detach().exp().cpu().tolist(),scalar_learning_rate=lr*tr['scalar_learning_rate']/tr['learning_rate'],seconds=time.monotonic()-train_start))
            state.update(completed_steps=completed,status='training',training_positions=completed*tr['tokens_per_step'])
            if wb:wb.log({'train/loss':loss_value,'train/learning_rate':lr,'train/grad_norm':float(grad)},step=completed)
            if completed==1 or completed%10==0:
                save(output/'training.json',history);save(output/'manifest.json',state);persist()
                emit('adapt_progress',run_name=output.name,step=completed,loss=loss_value,seconds=time.monotonic()-start)
            if completed in tr['checkpoint_steps']:
                path=output/f'state_step_{completed}.pt';tmp=path.with_suffix('.tmp')
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),completed_steps=completed,parent_completed_steps=2500,config=config),tmp)
                tmp.replace(path);state.setdefault('checkpoints',{})[str(completed)]=hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest_parameters(model,set(frozen_names))==frozen_before
                state['status']='validation';save(output/'manifest.json',state);persist()
                preds,metrics,_,checks=evaluate(model,validation,lengths,ev['batch_size'],ev['chunk_length'],deadline,base_states,arm)
                np.savez_compressed(output/f'validation_step_{completed}.npz',prediction=preds)
                state['validation'][str(completed)]=metrics;state['memory_checks'][str(completed)]=checks
                save(output/'manifest.json',state);persist()
                emit('adapt_validation',run_name=output.name,step=completed,mse64k=metrics[-1]['oracle_mse'],seconds=time.monotonic()-start)
                if wb:wb.log({'validation/mse64k':metrics[-1]['oracle_mse']},step=completed)
        assert stream.series_consumed*tr['length']==tr['total_training_tokens']==tr['steps']*tr['tokens_per_step']
        state.update(training_data_sha256=stream.digest.hexdigest(),series_consumed=stream.series_consumed,
            newly_trained_positions=(tr['steps']-resume_step)*tr['tokens_per_step'],
            frozen_parameter_sha256_after=digest_parameters(model,set(frozen_names)),trainable_parameter_sha256_after=digest_parameters(model,set(train_names)),status='final_test')
        assert state['frozen_parameter_sha256_after']==frozen_before
        assert state['trainable_parameter_sha256_after']!=train_before
        save(output/'training.json',history);save(output/'manifest.json',state);persist()
        del optimizer,x,y,loss,pred;torch.cuda.empty_cache()
        preds,metrics,_,_=evaluate(model,test,lengths,ev['batch_size'],ev['chunk_length'],deadline)
        np.savez_compressed(output/f'test_step_{tr["steps"]}.npz',prediction=preds);state['test'][str(tr['steps'])]=metrics
        if config.get('gate_profile'):state['gate_profiles']['after']=gate_profile(model,test,lengths,ev['batch_size'],ev['chunk_length'],preds)
        state.update(status='finished',elapsed_seconds=time.monotonic()-start)
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:2000]);raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start
        save(output/'manifest.json',state);save(output/'training.json',history);persist()
        if wb:wb.finish()
