"""CPU-only task feasibility check; never submits training or GPU work."""
import argparse,json,time,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forecast_nonlinear_data import features,sample_streams,references


def self_check():
    for d in (8,32):
        np.testing.assert_allclose((features(np.linspace(-100,100,127),d)**2).sum(-1),1,rtol=0,atol=1e-14)
        a=sample_streams(123,3,64,d);b=sample_streams(123,3,128,d)
        np.testing.assert_array_equal(a['weights'],b['weights']);np.testing.assert_array_equal(a['values'],b['values'][:,:66])
        ref=references(a['values'],a['weights'],[8,64])
        # Independent recursive Gaussian update versus the batch normal equations.
        for i in range(3):
            m=np.zeros(d);cov=np.eye(d)
            for t in range(64):
                x=features(a['values'][i,t],d);cx=cov@x;den=.25+x@cx
                m+=cx/den*(a['values'][i,t+1]-x@m);cov-=np.outer(cx,cx)/den
                if t+1 in (8,64):
                    j=[8,64].index(t+1);q=features(a['values'][i,t+1],d)
                    np.testing.assert_allclose(q@m,ref['bayes_mean'][i,j],rtol=0,atol=1e-11)
                    np.testing.assert_allclose(q@cov@q,ref['posterior_risk'][i,j],rtol=0,atol=1e-11)
    print('self_checks_passed',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=512);p.add_argument('--maximum',type=int,default=65536);p.add_argument('--seed',type=int,default=920100000);p.add_argument('--output',required=True);a=p.parse_args()
    self_check();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    lengths=[v for v in [64,128,256,512,1024,2048,4096,8192,16384,32768,65536] if v<=a.maximum]
    rows=[]
    for d in (8,32):
        start=time.monotonic();data=sample_streams(a.seed,a.count,a.maximum,d)
        print(json.dumps(dict(event='sampled',dimension=d,seconds=time.monotonic()-start)),flush=True)
        ref=references(data['values'],data['weights'],lengths)
        errors=(ref['bayes_mean']-ref['oracle_mean'])**2
        np.savez_compressed(out/f'd{d}_reference.npz',**ref,weights=data['weights'],query_values=data['values'][:,lengths],squared_error=errors)
        for j,h in enumerate(lengths):
            risk=ref['posterior_risk'][:,j]
            row=dict(dimension=d,history=h,series=a.count,seed=a.seed,bayes_mse=float(errors[:,j].mean()),bayes_mse_se=float(errors[:,j].std(ddof=1)/np.sqrt(a.count)),posterior_risk=float(risk.mean()),posterior_risk_se=float(risk.std(ddof=1)/np.sqrt(a.count)),effective_dimension=float(ref['effective_dimension'][:,j].mean()))
            rows.append(row);print(json.dumps(row),flush=True)
        print(json.dumps(dict(event='finished_dimension',dimension=d,seconds=time.monotonic()-start,observation_rms=float(np.sqrt(np.mean(data['values']**2))),max_abs_observation=float(np.abs(data['values']).max()))),flush=True)
        del data,ref
    (out/'metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
    (out/'task_spec.json').write_text(json.dumps(dict(family='fourier_transition_ar',dimensions=[8,32],period=8.,prior='independent N(0,1) weights per series',feature_order='cos(k*2*pi*y/8),sin(k*2*pi*y/8) for k=1..d/2',feature_scale='sqrt(2/d)',noise_std=.5,initial_value=0.,seed=a.seed,series=a.count,histories=lengths),indent=2)+'\n')

if __name__=='__main__':main()
