"""Frozen terminal-head refits; series-disjoint, history-local model selection."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np


def fit_affine(xfit, yfit, xtune, ytune, penalties):
    """Minimize mean squared error + lambda*||standardized weights||².

    The intercept is unpenalized. No evaluation data enters preprocessing or
    penalty selection. SVD handles lambda=0 without normal-equation inversion.
    """
    xfit, xtune = np.asarray(xfit, dtype=np.float64), np.asarray(xtune, dtype=np.float64)
    yfit, ytune = np.asarray(yfit, dtype=np.float64), np.asarray(ytune, dtype=np.float64)
    mu = xfit.mean(0)
    scale = np.maximum(xfit.std(0), 1e-6)
    x = (xfit-mu)/scale
    ymean = yfit.mean()
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    uy = u.T @ (yfit-ymean)
    candidates, losses = [], []
    for lam in penalties:
        if lam == 0:
            keep = s > np.finfo(float).eps*max(x.shape)*s[0]
            gain = np.divide(1., s, out=np.zeros_like(s), where=keep)
        else:
            gain = s/(s*s+len(x)*lam)
        w = (vt.T @ (gain*uy))/scale
        b = ymean-mu@w
        losses.append(float(np.mean((xtune@w+b-ytune)**2)))
        candidates.append((w,b))
    choice = int(np.argmin(losses))
    w,b = candidates[choice]
    return w,b,dict(selected_penalty=float(penalties[choice]),tuning_mse_by_penalty=losses,
                    fit_mse=float(np.mean((xfit@w+b-yfit)**2)),tune_mse=losses[choice],
                    features=xfit.shape[1],fit_series=len(xfit),penalties=list(penalties))


def run(config, output, persist=lambda: None):
    import torch
    from forecast_data import sample_streams, posterior_moments
    from forecast_reference import ReferenceForecaster
    from forecast_fixed512_train import save, emit, tokens_at
    from forecast_selective_reset import digest_model
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();p=config['probe'];deadline=start+p['soft_limit_seconds']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    checkpoint=Path(config['checkpoint_path'])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==config['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['completed_steps']==2500 and saved['config']['model']==config['model']
    model=ReferenceForecaster(config['model']).cuda().float()
    model.load_state_dict(saved['model']);del saved
    model.eval();model.requires_grad_(False);before=digest_model(model)
    state=dict(status='generating',run_name=output.name,config=config,parameter_sha256_before=before,completed_series=0)
    for name in config['source_sha256']:
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'manifest.json',state);persist()
    hook=None
    try:
        nf,nv,nt=p['fit_series'],p['tune_series'],p['test_series'];n=nf+nv+nt
        lengths=p['histories'];nh=len(lengths)
        data=sample_streams(p['data_seed'],n,max(lengths),config['data']['bound'],config['data']['noise_std'])
        values=data['values'];theta=data['theta'];query=values[:,lengths].copy()
        bayes=np.empty((n,nh));posterior=np.empty_like(bayes)
        # Bounded temporary memory, same exact prefix posterior as earlier runs.
        for i in range(0,n,128):
            v=values[i:i+128];sx=np.zeros(len(v));sy=np.zeros(len(v));last=0
            for j,t in enumerate(lengths):
                x,y=v[:,last:t],v[:,last+1:t+1]
                sx+=(x*x).sum(1);sy+=(x*y).sum(1)
                m,_=posterior_moments(sx,sy,config['data']['bound'],config['data']['noise_std'])
                posterior[i:i+128,j]=m;bayes[i:i+128,j]=m*v[:,t];last=t
        hidden=np.empty((n,nh,256),dtype=np.float32);native=np.empty((n,nh))
        native_w=model.output.weight.detach().cpu().double().numpy()[0]
        native_b=float(model.output.bias.detach().cpu()[0])
        capture={}
        def capture_last(module,args):
            capture['h']=args[0][:,-1].detach().float().cpu().numpy().copy()
        hook=model.output.register_forward_pre_hook(capture_last)
        checks=[];reproduction_max=0.
        state['status']='extracting';save(output/'manifest.json',state);persist()
        with torch.inference_mode():
            for i in range(0,n,p['batch_size']):
                if time.monotonic()>deadline:raise TimeoutError('Approved worker time limit approached')
                end=min(n,i+p['batch_size']);cache=None;last=0
                for j,t in enumerate(lengths):
                    while last<t:
                        stop=min(t,last+p['chunk_length'])
                        pred,cache=model(tokens_at(values[i:end],last,stop,'cuda'),states=cache,return_state=True)
                        last=stop
                    hidden[i:end,j]=capture['h']
                    native[i:end,j]=pred[:,-1].double().cpu().numpy()
                    reproduced=capture['h'].astype(np.float64)@native_w+native_b
                    diff=np.max(np.abs(reproduced-native[i:end,j]));reproduction_max=max(reproduction_max,float(diff))
                    np.testing.assert_allclose(reproduced,native[i:end,j],atol=1e-6,rtol=1e-6)
                    if i==0:
                        direct=model(tokens_at(values[:4],0,t,'cuda'))[:,-1].double().cpu().numpy()
                        delta=direct-native[:4,j]
                        ref=np.mean((direct-theta[:4]*values[:4,t])**2)
                        assert np.mean(delta**2)<max(1e-12,1e-4*ref)
                        checks.append(dict(history=t,max_abs_difference=float(abs(delta).max()),difference_mse=float(np.mean(delta**2))))
                del cache,pred
                if end%128==0 or end==n:
                    state.update(completed_series=end,elapsed_seconds=time.monotonic()-start,native_reproduction_max_abs=reproduction_max)
                    save(output/'manifest.json',state);persist()
                    emit('final_head_extract',run_name=output.name,series=end,total=n,seconds=time.monotonic()-start)
        hook.remove();hook=None
        after=digest_model(model);assert after==before
        del model,values,data;torch.cuda.empty_cache()
        state.update(status='fitting',parameter_sha256_after=after,streaming_checks=checks,
                     cohort_sha256=hashlib.sha256(theta.tobytes()+query.tobytes()).hexdigest())
        np.savez_compressed(output/'hidden_features.npz',hidden=hidden,native_weight=native_w,native_bias=native_b)
        split=np.array(['fit']*nf+['tune']*nv+['test']*nt)
        np.savez_compressed(output/'probe_reference.npz',theta=theta,query=query,bayes_forecast=bayes,
                            posterior_mean=posterior,model_prediction=native,histories=lengths,split=split)
        save(output/'manifest.json',state);persist()
        test=slice(nf+nv,n);tune=slice(nf,nf+nv)
        oracle=theta[test,None]*query[test];test_bayes=bayes[test]
        rows=[];predictions={};weights={};fits=[]
        for fit_history in p['fit_histories']:
            j=lengths.index(fit_history)
            for size in p['fit_subsets']:
                for family in ('hidden','calibration'):
                    if time.monotonic()>deadline:raise TimeoutError('Approved worker time limit approached')
                    x=hidden if family=='hidden' else native[:,:,None]
                    w,b,meta=fit_affine(x[:size,j],bayes[:size,j],x[tune,j],bayes[tune,j],p['penalties'])
                    key=f'{family}_fit{fit_history}_n{size}'
                    yp=np.einsum('nhd,d->nh',x[test].astype(np.float64),w)+b
                    assert np.isfinite(yp).all()
                    predictions[key]=yp;weights[key+'_weight']=w;weights[key+'_bias']=np.array(b)
                    fits.append(dict(key=key,fit_history=fit_history,family=family,**meta))
                    for k,t in enumerate(lengths):
                        rows.append(dict(key=key,family=family,fit_history=fit_history,fit_series=size,history=t,
                                         forecast_mse=float(np.mean((yp[:,k]-oracle[:,k])**2)),
                                         bayes_distance=float(np.mean((yp[:,k]-test_bayes[:,k])**2)),
                                         selected_penalty=meta['selected_penalty']))
            state['completed_fit_histories']=p['fit_histories'][:p['fit_histories'].index(fit_history)+1]
            save(output/'manifest.json',state);persist()
            emit('final_head_fitted',run_name=output.name,fit_history=fit_history,seconds=time.monotonic()-start)
        for label,yp in [('native',native[test]),('bayes',test_bayes)]:
            predictions[label]=yp
            for k,t in enumerate(lengths):
                rows.append(dict(key=label,family=label,fit_history=0,fit_series=0,history=t,
                                 forecast_mse=float(np.mean((yp[:,k]-oracle[:,k])**2)),
                                 bayes_distance=float(np.mean((yp[:,k]-test_bayes[:,k])**2)),selected_penalty=None))
        np.savez_compressed(output/'probe_predictions.npz',**predictions)
        np.savez_compressed(output/'refit_weights.npz',**weights)
        save(output/'probe_metrics.json',rows);save(output/'fit_selection.json',fits)
        state.update(status='finished',elapsed_seconds=time.monotonic()-start,number_of_fits=len(fits))
        return state
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1800]);raise
    finally:
        if hook is not None:hook.remove()
        state['elapsed_seconds']=time.monotonic()-start
        save(output/'manifest.json',state);persist()
