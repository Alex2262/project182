"""CPU-only AR(1) predictor comparison and prepared finite-response audit."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from forecast_component_adapt import prepare_data
from forecast_data import posterior_moments
from analyze_gpu_batching_pilot import bayes_gradient,verify_derivative
OUT=ROOT/'results/2026-11-30-cpu-predictor-audit'
LABEL={'gdn512':'GDN 512','gdn1024':'GDN 1k','gdn2048':'GDN 2k','gdn4096':'GDN 4k','reset':'Reset continuation','detach':'Detached carry','full':'Full backprop','transformer':'Transformer 512'}
START=time.monotonic()
def log(phase,**data):print(json.dumps(dict(phase=phase,seconds=round(time.monotonic()-START,2),**data)),flush=True)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def savejson(name,data):(OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def load_models(protocol,reference):
    source=json.loads((ROOT/'results/2026-11-30-fixed-cohort-comparison/summary.json').read_text())['sources']
    rows=[]
    for item in source:
        key=item['condition'];seed=item['seed'];d=ROOT/item['path']
        if key=='gdn512':
            # One actual parent evaluation; do not ensemble repeated predictions.
            parent=next(s for s in source if s['condition']=='full' and s['seed']==seed)
            d=ROOT/parent['path'];file=d/'test_step_0.npz'
        elif key in ('full','detach','reset'):file=d/'test_step_1000.npz'
        else:file=d/'test_predictions.npz'
        r=np.load(d/'test_reference.npz')
        for field in ('theta','oracle','bayes','histories','query'):
            assert digest(r[field])==protocol['reference_array_sha256'][field],(file,field)
        pred=np.load(file)['prediction']
        assert pred.shape==reference['oracle'].shape and np.isfinite(pred).all()
        rows.append(dict(condition=key,seed=seed,prediction=pred,path=str(file.relative_to(ROOT)),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    assert len(rows)==24 and len({(r['condition'],r['seed']) for r in rows})==24
    return rows

def predictors(values,hs,data):
    query=data['query'];n=len(values);sx=np.zeros(n);sy=np.zeros(n);last=0
    xx=[];xy=[]
    for t in hs:
        x=values[:,last:t];y=values[:,last+1:t+1]
        sx+=(x*x).sum(1);sy+=(x*y).sum(1);xx.append(sx.copy());xy.append(sy.copy());last=t
    xx=np.stack(xx,1);xy=np.stack(xy,1)
    out={'Bayes':data['bayes'],'OLS full':query*xy/xx,
         'Ridge matched prior':query*xy/(xx+.5**2/(.95**2/3))}
    for w in (128,512,2048,8192):
        forecasts=[]
        for j,t in enumerate(hs):
            lo=max(0,t-w);x=values[:,lo:t];y=values[:,lo+1:t+1]
            forecasts.append(query[:,j]*(x*y).sum(1)/(x*x).sum(1))
        out[f'OLS window {w}']=np.stack(forecasts,1)
    log('ordinary_predictors_complete')
    for half in (128,512,2048,8192):
        decay=np.exp(-np.log(2)/half);pred=np.empty_like(query)
        # Compiled SciPy recurrence; small row blocks bound memory use.
        for lo in range(0,n,64):
            x=values[lo:lo+64,:max(hs)];y=values[lo:lo+64,1:max(hs)+1]
            sx=lfilter([1.],[1.,-decay],x*x,axis=1)[:,hs-1]
            sy=lfilter([1.],[1.,-decay],x*y,axis=1)[:,hs-1]
            pred[lo:lo+64]=query[lo:lo+64]*sy/sx
        out[f'EWLS half-life {half}']=pred
        # Independently verify one coefficient with direct geometric weights.
        t=int(hs[-1]);weights=decay**np.arange(t-1,-1,-1)
        direct=query[0,-1]*np.dot(values[0,:t]*values[0,1:t+1],weights)/np.dot(values[0,:t]**2,weights)
        np.testing.assert_allclose(pred[0,-1],direct,rtol=1e-10,atol=1e-12)
        log('discounted_predictor_complete',half_life=half)
    return out

def analyze(models,rules,data,hs):
    fit=slice(0,512);test=slice(512,2048);selected=[];npz={};risks={name:np.mean((p-data['oracle'])**2,0).tolist() for name,p in rules.items()}
    for m in models:
        target=m['prediction'];x=rules['OLS full'];gain=float(np.clip(np.sum(x[fit]*target[fit])/np.sum(x[fit]**2),0,1))
        candidates=dict(rules);candidates['OLS full × fitted gain']=gain*x
        scores={name:float(np.mean((p[fit]-target[fit])**2)) for name,p in candidates.items()}
        # Bayes is an explicit comparator rather than part of simple-rule selection.
        winner=min((name for name in scores if name!='Bayes'),key=scores.get);pred=candidates[winner]
        bayes_disagreement=np.mean((target[test]-rules['Bayes'][test])**2,0)
        disagreement=np.mean((target[test]-pred[test])**2,0)
        row={k:v for k,v in m.items() if k!='prediction'}
        row.update(best_rule=winner,shrinkage_gain=gain,selection_mse=scores[winner],
                   test_mimic_mse=float(disagreement.mean()),test_bayes_mimic_mse=float(bayes_disagreement.mean()),
                   mimic_ratio_to_bayes=float(disagreement.mean()/bayes_disagreement.mean()),
                   test_mimic_by_history=disagreement.tolist(),test_bayes_mimic_by_history=bayes_disagreement.tolist(),
                   oracle_mse_all=np.mean((target-data['oracle'])**2,0).tolist(),
                   per_rule_test_mimic={name:float(np.mean((target[test]-p[test])**2)) for name,p in candidates.items()})
        selected.append(row);npz[f"{m['condition']}_{m['seed']}"]=pred
    np.savez_compressed(OUT/'selected_surrogate_predictions.npz',**npz)
    savejson('predictor_summary.json',dict(histories=hs.tolist(),classical_oracle_mse=risks,models=selected,
        fit_series=[0,511],report_series=[512,2047],main_risk_series=[0,2047],
        selection_objective='Mean squared discrepancy to the model forecast, equally pooled over eight histories; one fixed rule per checkpoint',
        parent_policy='For each 512-trained GDN use the full-continuation worker\'s saved step-0 prediction, not an ensemble of repeated evaluations',
        limitations=['The entire cohort was previously inspected; reporting split is disjoint from surrogate selection, not an untouched confirmation set.',
                     'Agreement with a simple estimator does not establish an internal mechanism.',
                     'The candidate grid is coarse; failure to match does not reject all forgetting or bias models.',
                     'Transformer seeds 185/186/187; GDN seeds 185/186/188.',
                     'Continuation checkpoints received more training positions than from-scratch checkpoints.']))
    plots(selected,risks,hs)
    log('predictor_comparison_complete',models=len(selected))
    return selected

def plots(rows,risks,hs):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for name in ['Bayes','OLS full','OLS window 128','OLS window 512','OLS window 2048','OLS window 8192']:
        axes[0].plot(hs,risks[name],'-o',ms=3,label=name)
    colors={'gdn512':'#d76a19','gdn4096':'#6b479c','full':'#268757','transformer':'#2867b2'}
    for key,c in colors.items():
        a=np.array([r['oracle_mse_all'] for r in rows if r['condition']==key]);axes[1].plot(hs,a.mean(0),'-o',color=c,label=LABEL[key]);axes[1].fill_between(hs,a.min(0),a.max(0),color=c,alpha=.12)
    for name,ls in [('Bayes','-'),('OLS window 512','--'),('OLS window 8192',':')]:axes[1].plot(hs,risks[name],ls,color='black',label=name)
    for ax in axes:
        ax.set(xscale='log',yscale='log',xlabel='Observed history',ylabel='MSE against oracle mean');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k']);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_title('Classical estimator headroom · 2,048 fixed series');axes[1].set_title('Neural means and seed ranges · same series')
    fig.tight_layout();fig.savefig(OUT/'predictor_headroom.png',dpi=180);fig.savefig(OUT/'predictor_headroom.pdf');plt.close(fig)
    order=list(LABEL);fig,ax=plt.subplots(figsize=(11,5));idx=np.arange(len(order));width=.36
    for off,field,label,color in [(-width/2,'test_bayes_mimic_mse','Bayes forecast','#777777'),(width/2,'test_mimic_mse','Selected simple rule','#2867b2')]:
        v=np.array([[r[field] for r in rows if r['condition']==k] for k in order]);means=v.mean(1)
        ax.bar(idx+off,means,width,label=label,color=color)
        ax.errorbar(idx+off,means,yerr=np.array([means-v.min(1),v.max(1)-means]),fmt='none',ecolor='black',capsize=3,lw=1)
    ax.set(yscale='log',ylabel='MSE relative to the neural forecast',title='Which predictor resembles the model? Lower is closer\nSelected on 512 series; evaluated on the other 1,536; bars average seeds, whiskers span seeds')
    ax.set_xticks(idx,[LABEL[k] for k in order],rotation=20,ha='right');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'surrogate_agreement.png',dpi=180);fig.savefig(OUT/'surrogate_agreement.pdf');plt.close(fig)

def prepare_perturbations(values,theta):
    dest=OUT/'perturbations';dest.mkdir(exist_ok=True)
    # Match the FP32 observations the models actually receive; Bayes arithmetic stays float64.
    base=values[:128,:16385].astype(np.float32);np.savez_compressed(dest/'base.npz',values=base,theta=theta[:128],series_ids=np.arange(128))
    rng=np.random.default_rng(93100003);manifest=[];refs=[];checks=[]
    for t in (2048,8192,16384):
        y=base[:,:t+1].astype(np.float64);f,g=bayes_gradient(y);checks.append(dict(history=t,finite_difference_max=verify_derivative(y[:2])))
        for lower,upper in ((1,512),(513,2048),(2049,8192),(8193,16384)):
            age=t-np.arange(t+1);idx=np.flatnonzero((age>=lower)&(age<=upper)&(np.arange(t+1)>0))
            if not len(idx):continue
            b=g[:,idx];norm=np.linalg.norm(b,axis=1);assert np.all(norm>1e-15)
            direction=b/np.sqrt(np.mean(b*b,axis=1))[:,None]
            random=rng.choice([-1.,1.],size=b.shape);control=random-b*(np.sum(random*b,1)/np.sum(b*b,1))[:,None]
            control/=np.sqrt(np.mean(control*control,axis=1))[:,None]
            aligned=direction.astype(np.float32);orthogonal=control.astype(np.float32)
            orth_rel=np.abs(np.sum(orthogonal*b,1))/(np.linalg.norm(orthogonal,axis=1)*norm)
            assert np.max(orth_rel)<1e-6
            name=f'directions_t{t}_age{lower}_{upper}.npz'
            np.savez_compressed(dest/name,indices=idx,aligned=aligned,orthogonal=orthogonal)
            for kind,vec in [('aligned',aligned),('orthogonal',orthogonal)]:
                for fraction in (.01,.03,.10):
                    epsilon=.5*fraction
                    for sign in (-1,1):
                        # Round additions to FP32 exactly as the planned forward evaluator will.
                        yp=base[:,:t+1].copy();yp[:,idx]=yp[:,idx]+np.float32(sign*epsilon)*vec
                        np.testing.assert_array_equal(yp[:,[0,t]],base[:,:t+1][:,[0,t]])
                        outside=np.ones(t+1,dtype=bool);outside[idx]=False
                        np.testing.assert_array_equal(yp[:,outside],base[:,:t+1][:,outside])
                        z=yp.astype(float);sx=np.sum(z[:,:-1]**2,1);sy=np.sum(z[:,:-1]*z[:,1:],1)
                        mean,_=posterior_moments(sx,sy,.95,.5);forecast=z[:,-1]*mean
                        assert np.isfinite(forecast).all()
                        refs.append(forecast)
                        manifest.append(dict(history=t,age_min=lower,age_max=min(upper,t-1),direction_file=name,
                            direction=kind,epsilon=epsilon,sign=sign,base_bayes=f.tolist()))
        log('perturbations_prepared',history=t)
    np.savez_compressed(dest/'bayes_references.npz',forecast=np.stack(refs),series_ids=np.arange(128))
    savejson('perturbation_plan.json',dict(status='CPU_PREPARED_NOT_GPU_LAUNCHED',protocol='ar1_comparison_v1',series_ids=list(range(128)),
        random_seed=93100003,cases=manifest,checks=checks,raw_input_dtype='float32',reference_dtype='float64',
        interpretation='Finite changes to past observations with current observation and y0 fixed; not an exact model Jacobian or naturally sampled AR process.',
        model_cases_per_checkpoint=len(manifest)*128,
        batched_forward_requirement='Keep batch sizes and prefix/chunk boundaries identical for base and perturbed examples; fresh recurrent/convolution/KV state per example.'))
    log('perturbation_preparation_complete',cases=len(manifest),series_per_case=128)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/'config/evaluation/ar1_comparison_v1.json').read_text());hs=np.asarray(protocol['histories'])
    # Use explicit multiply/add for uniform draws to match x86 coefficient arithmetic.
    parameter_seed,innovation_seed=np.random.SeedSequence(protocol['series_seed']).spawn(2)
    theta=np.random.default_rng(parameter_seed).random(protocol['series_count'])*1.9-.95
    cache=Path('/tmp/project182-canonical-values.npy')
    if cache.exists():
        values=np.load(cache,mmap_mode='r')
    else:
        noise=np.random.default_rng(innovation_seed).normal(scale=.5,size=(int(hs[-1])+1,len(theta)))
        values=np.zeros((len(theta),int(hs[-1])+2))
        for t in range(int(hs[-1])+1):values[:,t+1]=theta*values[:,t]+noise[t]
        del noise
    reference_path=ROOT/protocol['reference_source']
    with np.load(reference_path) as reference:
        data={key:reference[key].copy() for key in ('theta','query','oracle','bayes')}
    np.testing.assert_array_equal(theta,data['theta'])
    np.testing.assert_array_equal(values[:,hs],data['query'])
    data['values']=values
    sx=np.zeros(len(theta));sy=sx.copy();last=0;errors=[]
    for j,t in enumerate(hs):
        x=values[:,last:t];y=values[:,last+1:t+1]
        sx+=(x*x).sum(1);sy+=(x*y).sum(1)
        mean,_=posterior_moments(sx,sy,.95,.5)
        errors.append(float(np.max(np.abs(mean*data['query'][:,j]-data['bayes'][:,j]))));last=t
    assert max(errors)<1e-12,errors
    pilot_path=ROOT/'results/2026-11-30-gpu-batching-pilot/raw/A100-80GB/reference.npz'
    with np.load(pilot_path) as pilot:
        np.testing.assert_array_equal(values[:len(pilot['sensitivity_observations']),:16385].astype(np.float32),pilot['sensitivity_observations'])

    for key in ('theta','query','oracle','bayes'):
        assert digest(data[key])==protocol['reference_array_sha256'][key],key
    assert digest(hs)==protocol['reference_array_sha256']['histories']
    stream_hash=hashlib.sha256(memoryview(data['values']).cast('B')).hexdigest()
    expected=json.loads((ROOT/'results/2026-11-30-fixed-cohort-comparison/summary.json').read_text())['complete_stream_sha256']
    savejson('cohort_verification.json',dict(expected_stream_sha256=expected,local_stream_sha256=stream_hash,bitwise_stream_match=stream_hash==expected,query_and_theta_exact=True,bayes_max_abs_difference_by_history=errors,pilot_16_fp32_histories_exact=True,note='Local ARM regeneration differs in full float64 stream hash from saved x86 generation. Saved scoring references are used unchanged; all queried values and coefficients match exactly, posterior forecasts agree within 1e-12, and all first-16 FP32 histories through 16k match the saved GPU pilot exactly.'))
    log('cohort_checks_passed',series=len(data['values']),histories=hs.tolist(),stream_sha256=stream_hash)
    models=load_models(protocol,data);rules=predictors(data['values'],hs,data)
    np.savez_compressed(OUT/'classical_predictions.npz',histories=hs,names=np.array(list(rules)),prediction=np.stack(list(rules.values())),oracle=data['oracle'],bayes=data['bayes'])
    rows=analyze(models,rules,data,hs)
    prepare_perturbations(data['values'],data['theta'])
    savejson('completion.json',dict(status='finished',wall_seconds=time.monotonic()-START,compute='local CPU only; no time cap; no Modal calls',
        protocol=protocol,complete_stream_sha256=stream_hash,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    log('finished')
    for condition in LABEL:
        rr=[r for r in rows if r['condition']==condition]
        print(condition,[(r['seed'],r['best_rule'],round(r['mimic_ratio_to_bayes'],3),round(r['shrinkage_gain'],5)) for r in rr],flush=True)
if __name__=='__main__':main()
