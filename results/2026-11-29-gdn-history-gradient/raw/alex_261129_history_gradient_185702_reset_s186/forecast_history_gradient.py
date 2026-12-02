"""Matched full / truncated-carry / reset training on identical AR(1) streams."""
import hashlib, time, traceback, inspect
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_fixed512_data import FixedTrainingStream
from forecast_fixed512_train import save, emit, scheduled_lr, tokens_at
from forecast_component_adapt import prepare_data, evaluate


def copied_cache(cache, detach=True):
    from fla.models.cache_utils import Cache
    def rec(x):
        if isinstance(x,torch.Tensor):return (x.detach() if detach else x).clone()
        if isinstance(x,dict):return {k:rec(v) for k,v in x.items()}
        if isinstance(x,tuple):return tuple(rec(v) for v in x)
        if isinstance(x,list):return [rec(v) for v in x]
        return x
    return Cache.from_legacy_cache(rec(cache.to_legacy_cache()),seen_tokens=cache.get_seq_length())


def forwards(model,x,arm,boundary=512):
    ys=[];cache=None
    for lo in range(0,x.shape[1],boundary):
        if arm=='reset':cache=None
        y,cache=model(x[:,lo:lo+boundary],states=cache,return_state=True)
        ys.append(y)
        cache=copied_cache(cache,detach=arm!='full')
    return torch.cat(ys,dim=1)


def backward_batch(model,values,arm,tr):
    """Exactly one batch-mean objective; caller clips/steps once afterward."""
    batch=tr['batch_size'];length=tr['length'];micro=tr['microbatch_size'];loss_value=0.
    for off in range(0,batch,micro):
        v=values[off:off+micro];x=tokens_at(v,0,length,'cuda');target=torch.as_tensor(v[:,2:],device='cuda',dtype=torch.float32)
        cache=None;full_loss=None
        for lo in range(0,length,512):
            if arm=='reset':cache=None
            pred,cache=model(x[:,lo:lo+512],states=cache,return_state=True)
            loss=(pred-target[:,lo:lo+512]).square().sum()/(batch*length)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss_value+=float(loss.detach())
            if arm=='full':full_loss=loss if full_loss is None else full_loss+loss
            else:loss.backward()
            cache=copied_cache(cache,detach=arm!='full')
            del pred,loss
        if arm=='full':full_loss.backward()
        del cache,full_loss
        del x,target
    return loss_value


def preflight(model):
    from forecast_data import sample_streams
    model.train();v=sample_streams(94090003,2,1024,.95,.5)['values'];x=tokens_at(v,0,1024,'cuda')
    out={}
    with torch.no_grad():
        full=forwards(model,x,'full');carry=forwards(model,x,'detach');reset=forwards(model,x,'reset')
        reference=torch.cat([model(x[:,i:i+512]) for i in [0,512]],1)
        out['carry_full_max_abs']=float((full-carry).abs().max())
        out['carry_full_difference_mse']=float((full-carry).square().mean())
        out['reset_independent_max_abs']=float((reset-reference).abs().max())
        # Cache output changes fused-convolution execution. BF16 rounding can differ.
        assert out['carry_full_difference_mse']==0,out
        assert out['reset_independent_max_abs']<.003,out
    for arm in ['full','detach','reset']:
        model.zero_grad(set_to_none=True);z=x.detach().clone().requires_grad_(True)
        pred=forwards(model,z,arm);loss=pred[:,512:].square().mean()
        grad=torch.autograd.grad(loss,z)[0]
        prefix=float(grad[:,:512].abs().sum());suffix=float(grad[:,512:].abs().sum())
        out[arm+'_prefix_input_gradient_l1']=prefix;out[arm+'_suffix_input_gradient_l1']=suffix
        assert suffix>0
        if arm=='full':assert prefix>0
        else:assert prefix==0
        del z,pred,loss,grad
    # Verify that graph-preserving segmentation matches ordinary full training
    # in FP32, avoiding BF16 fused-versus-unfused rounding as the criterion.
    old_precision=model.config['precision'];model.config['precision']='float32'
    model.zero_grad(set_to_none=True);native=model(x);native_loss=native.square().mean();native_loss.backward()
    native_grads={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True);segmented=forwards(model,x,'full');segmented.square().mean().backward()
    num=den=0.
    for n,p in model.named_parameters():
        if p.grad is not None:num+=float((p.grad-native_grads[n]).double().square().sum());den+=float(native_grads[n].double().square().sum())
    out['fp32_full_native_forward_max_abs']=float((native-segmented).abs().max())
    out['fp32_full_native_gradient_relative_error']=(num/max(den,1e-30))**.5
    assert out['fp32_full_native_forward_max_abs']<1e-4,out
    assert out['fp32_full_native_gradient_relative_error']<.005,out
    model.config['precision']=old_precision;del native,segmented,native_loss,native_grads
    # Check segmented accumulation equals an explicitly concatenated reset objective.
    tr=dict(batch_size=2,microbatch_size=2,length=1024)
    model.zero_grad(set_to_none=True);acc_loss=backward_batch(model,v,'reset',tr)
    acc={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True);target=torch.as_tensor(v[:,2:],device='cuda',dtype=torch.float32)
    pred=forwards(model,x,'reset');loss=(pred-target).square().mean();loss.backward()
    num=den=0.
    for n,p in model.named_parameters():
        if p.grad is not None:num+=float((p.grad-acc[n]).double().square().sum());den+=float(p.grad.double().square().sum())
    out['reset_accumulation_gradient_relative_error']=(num/max(den,1e-30))**.5
    out['reset_accumulation_loss_difference']=abs(acc_loss-float(loss))
    assert out['reset_accumulation_gradient_relative_error']<.02,out
    assert out['reset_accumulation_loss_difference']<1e-6,out
    model.zero_grad(set_to_none=True);del acc,pred,loss
    torch.cuda.empty_cache();out['status']='passed';return out


def run(c,output,persist=lambda:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+c['modal']['work_soft_limit_seconds'];tr=c['adaptation'];ev=c['adapt_eval'];arm=c['arm'];wb=None
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest');torch.manual_seed(c['training']['seed'])
    for n,sha in c['source_sha256'].items():
        data=Path(__file__).with_name(n).read_bytes();assert hashlib.sha256(data).hexdigest()==sha;(output/n).write_bytes(data)
    m=dict(status='loading',run_name=c['run_name'],config=c,completed_steps=0,training_positions=0,validation={},test={})
    save(output/'manifest.json',m);persist()
    try:
        path=Path(c['checkpoint_path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==c['checkpoint_sha256']
        parent=torch.load(path,map_location='cpu',weights_only=False);assert parent['completed_steps']==2500 and parent['config']['model']==c['model']
        model=ReferenceForecaster(c['model']).cuda().float();model.load_state_dict(parent['model']);del parent
        m['parameters']=sum(p.numel() for p in model.parameters());assert m['parameters']==4484897
        if c.get('forward_execution')=='layerwise_batched_v1':
            import json
            from forecast_history_gradient_fast import backward_batch_fast
            checked=json.loads(Path(c['implementation_benchmark']['path']).read_text())
            assert checked['status']=='finished'
            assert checked['config']['parent_config']['model']==c['model']
            assert checked['config']['parent_config']['adaptation']==tr
            for name in c['source_sha256']:
                if name!='forecast_history_gradient.py':
                    assert checked['config']['source_sha256'][name]==c['source_sha256'][name]
            for check in checked['checks'].values():
                assert check['gradient_relative_error']<1e-4 and check['forward_max_abs']<1e-4
            train_backward=backward_batch_fast
            m['implementation_validation']=dict(benchmark=c['implementation_benchmark'],status='passed')
        else:train_backward=backward_batch
        if c.get('preflight'):
            m['status']='preflight';save(output/'manifest.json',m);persist();m['preflight']=preflight(model)
            save(output/'preflight.json',m['preflight']);save(output/'manifest.json',m);persist();emit('preflight_passed',run=c['run_name'],checks=m['preflight'])
        opt=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'],betas=tuple(tr['betas']),eps=tr['eps'],weight_decay=0.)
        try:
            import wandb
            if wandb.Api(timeout=15).viewer.username!=c['wandb']['username']:raise PermissionError('Personal W&B account mismatch')
            wb=wandb.init(entity=c['wandb']['entity'],project=c['wandb']['project'],name=c['run_name'],id=c['run_name'],config=c,dir='/tmp',settings=wandb.Settings(init_timeout=30,disable_git=True,save_code=False))
        except PermissionError:raise
        except Exception as e:m['wandb_warning']=type(e).__name__
        lengths=ev['validation_histories'];validation=prepare_data(ev['validation_seed'],ev['validation_series'],lengths,c['data'])
        np.savez_compressed(output/'validation_reference.npz',theta=validation['theta'],query=validation['query'],oracle=validation['oracle'],bayes=validation['bayes'],histories=lengths)
        def val(step):
            m['status']='validation';save(output/'manifest.json',m);persist()
            pred,metrics,_,_=evaluate(model,validation,lengths,8,4096,deadline)
            np.savez_compressed(output/f'validation_step_{step}.npz',prediction=pred);m['validation'][str(step)]=metrics
            save(output/'manifest.json',m);persist();emit('validation',run=c['run_name'],step=step,metrics=metrics)
        val(0)
        stream=FixedTrainingStream(tr['data_seed'],tr['length'],c['data']['bound'],c['data']['noise_std']);history=[];training_start=time.monotonic()
        for step in range(tr['steps']):
            if time.monotonic()>deadline:raise TimeoutError('Approved worker time limit approached')
            model.train();lr=scheduled_lr(tr,step)
            for group in opt.param_groups:group['lr']=lr
            opt.zero_grad(set_to_none=True);data=stream.batch(tr['batch_size']);tick=time.monotonic()
            loss=train_backward(model,data['values'],arm,tr)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
            done=step+1;row=dict(step=done,loss=loss,learning_rate=lr,grad_norm=float(norm),step_seconds=time.monotonic()-tick,positions=done*tr['tokens_per_step'],seconds=time.monotonic()-training_start)
            history.append(row);m.update(status='training',completed_steps=done,training_positions=row['positions'],training_data_sha256=stream.digest.hexdigest(),elapsed_seconds=time.monotonic()-start)
            if wb:wb.log({'train/'+k:v for k,v in row.items()},step=done)
            if done==1 or done%10==0:
                save(output/'training.json',history);save(output/'manifest.json',m);persist();emit('progress',run=c['run_name'],**row)
            if done in tr['checkpoint_steps']:
                tmp=output/f'state_step_{done}.pt.partial';torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),completed_steps=done,config=c),tmp);tmp.replace(output/f'state_step_{done}.pt');persist();val(done)
        del validation;torch.cuda.empty_cache()
        m['status']='final_test';save(output/'manifest.json',m);persist()
        test=prepare_data(ev['test_seed'],ev['test_series'],ev['histories'],c['data'])
        np.savez_compressed(output/'test_reference.npz',theta=test['theta'],query=test['query'],oracle=test['oracle'],bayes=test['bayes'],histories=ev['histories'])
        for step in [1000,0]:
            if step==0:
                parent=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(parent['model']);del parent
            pred,metrics,_,_=evaluate(model,test,ev['histories'],8,4096,deadline)
            np.savez_compressed(output/f'test_step_{step}.npz',prediction=pred);m['test'][str(step)]=metrics
            save(output/'manifest.json',m);persist();emit('test',run=c['run_name'],step=step,metrics=metrics)
        m.update(status='finished',elapsed_seconds=time.monotonic()-start);save(output/'training.json',history)
    except Exception as e:
        m.update(status='failed',error=type(e).__name__+': '+str(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-start);raise
    finally:
        save(output/'manifest.json',m);persist()
        if wb:wb.finish()
    return m
