"""Frozen GDN state probes, with disjoint fit/tuning/test series and linear ridge readouts.

Only recurrent matrices are features. Fit-series centering and a single RMS scale
per head preserve coordinate geometry; no latent coefficient enters fitting.
Coefficient probes target the exact posterior mean. Their decoded forecasts are
formed by multiplying by the observed query value. Raw states remain temporary;
all fitted readouts, predictions, references and selected penalties are released.
"""
import hashlib,time
from pathlib import Path
import numpy as np
import torch
from forecast_data import sample_streams,posterior_moments
from forecast_reference import ReferenceForecaster
from forecast_fixed512_train import save,emit,tokens_at,window_reference
from forecast_selective_reset import digest_model


def fit_probe(x, target, query, nfit, ntune, penalties, groups, output, key):
    """Solve full-feature ridge in the dual; select penalties on tuning series only."""
    d=x.shape[1]; train=x[:nfit]; mu=train.mean(0,keepdim=True)
    xc=x-mu
    scale=xc[:nfit].reshape(nfit,groups,-1).square().mean((0,2)).sqrt().clamp_min(1e-8)
    feature_scale=scale.repeat_interleave(d//groups).unsqueeze(0)
    xc=xc/feature_scale
    a=xc[:nfit]; b=xc[nfit:nfit+ntune]
    y=torch.as_tensor(target,device='cuda',dtype=torch.float64); ymean=y[:nfit].mean(0)
    yc=y[:nfit]-ymean
    k=(a@a.T/d).double(); k=(k+k.T)/2
    eig,v=torch.linalg.eigh(k)
    proj=v.T@yc
    kv=(b@a.T/d).double()
    values=[]; losses=[]
    for lam in penalties:
        dual=v@(proj/(eig[:,None]+nfit*lam))
        yp=kv@dual+ymean
        loss=(yp-y[nfit:nfit+ntune]).square().mean(0)
        losses.append(loss);values.append(dual)
    losses=torch.stack(losses); choice=losses.argmin(0)
    dual=torch.stack([values[int(choice[j])][:,j] for j in range(y.shape[1])],1)
    coef=(a.T.double()@dual/d)
    bias=ymean-(mu.double()/feature_scale.double())@coef
    rawcoef=coef/feature_scale.T.double()
    predictions=(x.double()@rawcoef+bias).cpu().numpy()
    np.savez_compressed(output/f'weights_{key}.npz',coefficient=rawcoef.cpu().numpy(),intercept=bias.cpu().numpy(),head_rms=scale.cpu().numpy(),feature_mean=mu.cpu().numpy())
    meta=dict(selected_penalty=[float(penalties[int(i)]) for i in choice],tuning_mse=losses.cpu().tolist(),penalties=penalties,feature_dimension=d,fit_series=nfit,tuning_series=ntune)
    return predictions,meta,(rawcoef,bias)


@torch.no_grad()
def run(config,output,persist=lambda:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); p=config['probe']; deadline=start+p['soft_limit_seconds']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    checkpoint=Path(config['checkpoint_path']);assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==config['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['completed_steps']==2500 and saved['config']['model']==config['model']
    model=ReferenceForecaster(config['model']).cuda().float();model.load_state_dict(saved['model']);del saved
    model.eval();model.requires_grad_(False);before=digest_model(model)
    state=dict(status='extracting',run_name=output.name,config=config,parameter_sha256_before=before,completed_series=0)
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'manifest.json',state);persist()
    nfit,ntune,ntest=p['fit_series'],p['tune_series'],p['test_series'];n=nfit+ntune+ntest
    lengths=p['histories'];h=len(lengths);dims=4*4*128*64
    states=np.memmap('/tmp/probe_states.dat',mode='w+',dtype='float32',shape=(h,n,dims))
    try:
        data=sample_streams(p['data_seed'],n,max(lengths),config['data']['bound'],config['data']['noise_std']);values=data['values'];theta=data['theta']
        query=values[:,lengths];target=np.empty((n,h,2));sxx=np.empty((n,h));sxy=np.empty((n,h))
        for j,t in enumerate(lengths):
            x=values[:,:t];y=values[:,1:t+1]
            sxx[:,j]=(x*x).sum(1);sxy[:,j]=(x*y).sum(1)
            mean,var=posterior_moments(sxx[:,j],sxy[:,j],config['data']['bound'],config['data']['noise_std'])
            assert np.all(var>0);target[:,j,0]=mean;target[:,j,1]=np.log(var)
        original=np.empty((n,h)); checks=[]
        for i in range(0,n,p['batch_size']):
            if time.monotonic()>deadline:raise TimeoutError('Approved probing time limit exceeded')
            end=min(n,i+p['batch_size']);cache=None;last=0
            for j,t in enumerate(lengths):
                pred,cache=model(tokens_at(values[i:end],last,t,'cuda'),states=cache,return_state=True)
                original[i:end,j]=pred[:,-1].double().cpu().numpy()
                entries=cache.to_legacy_cache();z=torch.stack([entry['recurrent_state'].float() for entry in entries],1)
                assert z.shape==(end-i,4,4,128,64)
                states[j,i:end]=z.reshape(end-i,-1).cpu().numpy();last=t
                if i==0:
                    direct=model(tokens_at(values[i:end],0,t,'cuda'))[:,-1].double().cpu().numpy()
                    diff=direct-original[i:end,j]
                    ref=np.mean((direct-theta[i:end]*values[i:end,t])**2)
                    assert np.mean(diff**2)<max(1e-12,.01*ref)
                    checks.append(dict(history=t,max_abs_difference=float(abs(diff).max()),difference_mse=float(np.mean(diff**2))))
            del cache,pred,z,entries
            if end%128==0 or end==n:
                state['completed_series']=end;save(output/'manifest.json',state);persist();emit('probe_extract',run_name=output.name,series=end,total=n,seconds=time.monotonic()-start)
        states.flush();after=digest_model(model);assert after==before;del model;torch.cuda.empty_cache()
        test=slice(nfit+ntune,n);window_bayes,_=window_reference(values[test],lengths,512)
        np.savez_compressed(output/'probe_reference.npz',theta=theta,query=query,posterior_mean=target[:,:,0],posterior_log_variance=target[:,:,1],sxx=sxx,sxy=sxy,model_prediction=original,histories=lengths,window_bayes_test=window_bayes,split=np.array(['fit']*nfit+['tune']*ntune+['test']*ntest))
        state.update(status='probing',split_controls=checks,cohort_sha256=hashlib.sha256(theta.tobytes()+query.tobytes()).hexdigest(),parameter_sha256_after=after)
        # The parameters were read-only and no optimizer is constructed.
        save(output/'manifest.json',state);persist()
        rows=[];predictions={};specs=[('all',0,dims,16)]+[(f'layer{l+1}',l*32768,(l+1)*32768,4) for l in range(4)]+[(f'L4H{k+1}',98304+k*8192,98304+(k+1)*8192,1) for k in range(4)]
        def record(key,pred,meta,j):
            assert np.isfinite(pred).all()
            yp=pred[test,0];qq=query[test,j];bayes=target[test,j,0];oracle=theta[test]*qq
            row=dict(key=key,history=lengths[j],coefficient_mse_vs_bayes=float(np.mean((yp-bayes)**2)),forecast_mse=float(np.mean((yp*qq-oracle)**2)),forecast_excess_vs_bayes=float(np.mean(((yp-bayes)*qq)**2)),log_variance_mse=float(np.mean((pred[test,1]-target[test,j,1])**2)),**meta)
            rows.append(row);predictions[key]=pred[test];save(output/'probe_metrics.json',rows)
            np.savez_compressed(output/'probe_predictions.npz',**predictions)
        short_weights=None
        for j,t in enumerate(lengths):
            for label,lo,hi,groups in specs:
                if time.monotonic()>deadline:raise TimeoutError('Approved probing time limit exceeded')
                x=torch.as_tensor(np.array(states[j,:,lo:hi]),device='cuda')
                key=f'matched_{label}_h{t}'
                yp,meta,weights=fit_probe(x,target[:,j],query[:,j],nfit,ntune,p['penalties'],groups,output,key)
                record(key,yp,meta,j)
                if label=='all':
                    if j==0:short_weights=tuple(v.clone() for v in weights)
                    shortpred=(x.double()@short_weights[0]+short_weights[1]).cpu().numpy()
                    record(f'short_all_h{t}',shortpred,dict(fit_history=512,fit_series=nfit),j)
                del x,weights
            # Observation-only diagnostic with the same ridge-selection protocol.
            a,b=values[:,t-1],values[:,t]
            recent=np.stack([a,b,a*a,a*b,b*b],1).astype('float32')
            yp,meta,_=fit_probe(torch.as_tensor(recent,device='cuda'),target[:,j],query[:,j],nfit,ntune,p['penalties'],1,output,f'matched_recent_h{t}')
            record(f'matched_recent_h{t}',yp,meta,j)
            state['completed_probe_histories']=lengths[:j+1];save(output/'manifest.json',state);persist();emit('probe_fitted',run_name=output.name,history=t,seconds=time.monotonic()-start)
        # One observation per fit/tuning series at a deterministically assigned length.
        # Test-series states and labels are never involved in fitting or selection.
        assignment=np.arange(n)%4;mixindices=np.array([0,2,4,6])[assignment]
        mixed=np.stack([states[mixindices[i],i] for i in range(n)])
        mixtarget=target[np.arange(n),mixindices]
        xp=torch.as_tensor(mixed,device='cuda');yp,meta,weights=fit_probe(xp,mixtarget,query[np.arange(n),mixindices],nfit,ntune,p['penalties'],16,output,'mixed_all');del xp,mixed
        for j,t in enumerate(lengths):
            x=torch.as_tensor(np.array(states[j]),device='cuda')
            pred=(x.double()@weights[0]+weights[1]).cpu().numpy();record(f'mixed_all_h{t}',pred,meta,j);del x
        state.update(status='finished',elapsed_seconds=time.monotonic()-start,rows=rows)
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800]);raise
    finally:
        state['elapsed_seconds']=time.monotonic()-start;save(output/'manifest.json',state);persist()
        del states
        Path('/tmp/probe_states.dat').unlink(missing_ok=True)
