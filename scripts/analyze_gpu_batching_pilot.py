"""Local-only hardware comparison and Bayes-aligned sensitivity summaries."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import truncnorm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]


def bayes_gradient(y,bound=.95,sigma=.5):
    sx=np.sum(y[:,:-1]**2,axis=1);sy=np.sum(y[:,:-1]*y[:,1:],axis=1)
    loc=sy/sx;scale=sigma/np.sqrt(sx)
    mu,var,skew=truncnorm.stats((-bound-loc)/scale,(bound-loc)/scale,loc=loc,scale=scale,moments='mvs')
    central3=skew*var**1.5
    dmx=-(central3+2*mu*var)/(2*sigma**2);dmy=var/sigma**2
    dsx=np.zeros_like(y);dsx[:,:-1]=2*y[:,:-1]
    dsy=np.zeros_like(y);dsy[:,0]=y[:,1];dsy[:,-1]=y[:,-2];dsy[:,1:-1]=y[:,:-2]+y[:,2:]
    g=y[:,-1,None]*(dmx[:,None]*dsx+dmy[:,None]*dsy);g[:,-1]+=mu
    return mu*y[:,-1],g


def verify_derivative(y):
    _,g=bayes_gradient(y)
    errors=[]
    for j in [1,19,y.shape[1]//2,y.shape[1]-2,y.shape[1]-1]:
        eps=1e-5;plus=y.copy();minus=y.copy();plus[:,j]+=eps;minus[:,j]-=eps
        fd=(bayes_gradient(plus)[0]-bayes_gradient(minus)[0])/(2*eps)
        errors.append(float(np.max(np.abs(fd-g[:,j]))))
    assert max(errors)<1e-7,errors
    return max(errors)


def main():
    plan=json.loads((ROOT/'config/evaluation/gpu_batching_pilot_approved.json').read_text())
    control=ROOT/'outputs/forecast_reference_train_control'/plan['batch_name']/'artifacts'
    out=ROOT/'results/2026-11-30-gpu-batching-pilot';out.mkdir(parents=True,exist_ok=True)
    rates={'H100':4.329648,'A100-80GB':2.878848}
    status_path=control.parent/'latest_status.json'
    server={r['gpu']:r for r in json.loads(status_path.read_text())} if status_path.exists() else {}
    manifests={gpu:json.loads((control/gpu/'manifest.json').read_text()) for gpu in rates if (control/gpu/'manifest.json').exists()}
    for m in manifests.values():
        if 'verified_reference_hashes' in m:
            assert m['verified_reference_hashes']==plan['comparison_protocol']['reference_array_sha256']
    refs=[np.load(control/gpu/'reference.npz') for gpu in manifests if (control/gpu/'reference.npz').exists()]
    if len(refs)==2:
        for key in refs[0].files:np.testing.assert_array_equal(refs[0][key],refs[1][key])
    summary=dict(batch=plan['batch_name'],hardware={},sensitivity=[])
    colors={'H100':'#2867b2','A100-80GB':'#d76a19'}
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,family in zip(axes,['gated_deltanet_512','transformer_nope_512']):
        for gpu,m in manifests.items():
            rows=[r for r in m['records'] if r['phase']=='forward_benchmark' and r['model']==family and 'seconds_per_series' in r]
            if rows:
                ax.plot([r['batch'] for r in rows],[1/r['seconds_per_series'] for r in rows],'-',label=gpu,color=colors[gpu])
                for r in rows:
                    ax.scatter(r['batch'],1/r['seconds_per_series'],marker='o' if r['passed'] else 'x',color=colors[gpu],s=55)
        ax.set(xlabel='Series per batch',ylabel='Series per second',title='GDN (4 × 256)' if family.startswith('gated') else 'Transformer (4 × 256)');ax.set_xticks([8,16,32] if family.startswith('gated') else [4,8,16]);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Forward evaluation: 512 through 64k; crosses fail preset prediction-agreement threshold');fig.tight_layout();fig.savefig(out/'throughput.png',dpi=180);fig.savefig(out/'throughput.pdf');plt.close(fig)
    for gpu,m in manifests.items():
        best=[]
        for phase in ['forward_benchmark','gradient_benchmark']:
            for key in ['gated_deltanet_512','transformer_nope_512']:
                rows=[r for r in m['records'] if r['phase']==phase and r['model']==key and r.get('passed')]
                if rows:
                    r=min(rows,key=lambda r:r['seconds_per_series'])
                    best.append(dict(phase=phase,model=key,batch=r['batch'],seconds_per_series=r['seconds_per_series'],
                                     projected_2048_series_usd=r['seconds_per_series']*2048*rates[gpu]/3600))
        timed_out='TIMEOUT' in server.get(gpu,{}).get('server_status',[])
        seconds=900 if timed_out else m['elapsed_seconds']
        summary['hardware'][gpu]=dict(status='TIMEOUT' if timed_out else m['status'],gpu_actual=m['gpu_actual'],worker_seconds=seconds,
                                     last_saved_seconds=m['elapsed_seconds'],estimated_processing_usd=seconds*rates[gpu]/3600,best=best)
    styles={'gated_deltanet_512':('#d76a19','GDN trained 512'),'gated_deltanet_4096':('#3b8e57','GDN trained 4k'),'transformer_nope_512':('#2867b2','Transformer trained 512')}
    fig,ax=plt.subplots(figsize=(8,5))
    plotted=False
    for gpu in manifests:
        directory=control/gpu
        if not (directory/'reference.npz').exists():continue
        ref=np.load(directory/'reference.npz');hs=ref['histories']
        if not plotted:ax.plot(hs,np.mean((ref['bayes']-ref['oracle'])**2,axis=0),'-o',color='black',label='Bayes')
        for key,(color,label) in styles.items():
            path=directory/f'{key}_forward.npz'
            if path.exists():
                pred=np.load(path)['prediction'];err=np.mean((pred-ref['oracle'])**2,axis=0)
                ax.plot(hs,err,('-o' if gpu=='H100' else '--x'),color=color,label=label+' · '+gpu)
                plotted=True
    ax.set(xscale='log',yscale='log',xlabel='Observed history',ylabel='MSE against oracle conditional mean',title='Paired pilot: 128 series, seed 185; identical data on both GPUs')
    ax.set_xticks([512,2048,8192,32768,65536],['512','2k','8k','32k','64k']);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'forecast_results.png',dpi=180);fig.savefig(out/'forecast_results.pdf');plt.close(fig)
    for gpu,m in manifests.items():
        directory=control/gpu;rp=directory/'reference.npz'
        if not rp.exists():continue
        ref=np.load(rp)
        for key in styles:
            for h in [2048,8192,16384]:
                path=directory/f'{key}_sensitivity_{h}.npz'
                if not path.exists():continue
                result=np.load(path);y=ref['sensitivity_observations'][:,:h+1].astype(float)
                max_fd=verify_derivative(y[:2]);bpred,bg=bayes_gradient(y);g=result['gradient'].astype(float)
                # Exclude deterministic y0 and the current observation's direct AR effect.
                gp=g[:,1:-1];bp=bg[:,1:-1]
                cosine=np.sum(gp*bp,axis=1)/np.maximum(np.linalg.norm(gp,axis=1)*np.linalg.norm(bp,axis=1),1e-30)
                age=h-np.arange(1,h);old=age>512
                frac=np.sum(gp[:,old]**2,axis=1)/np.maximum(np.sum(gp**2,axis=1),1e-30)
                bfrac=np.sum(bp[:,old]**2,axis=1)/np.maximum(np.sum(bp**2,axis=1),1e-30)
                summary['sensitivity'].append(dict(gpu=gpu,model=key,history=h,past_gradient_cosine_mean=float(np.mean(cosine)),
                    old_evidence_energy_fraction=float(np.mean(frac)),bayes_old_energy_fraction=float(np.mean(bfrac)),
                    finite_difference_max_abs=max_fd,series=16))
    if summary['sensitivity']:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for key,(color,label) in styles.items():
            for gpu in manifests:
                rows=[r for r in summary['sensitivity'] if r['model']==key and r['gpu']==gpu]
                if rows:
                    ls='-o' if gpu=='H100' else '--x'
                    axes[0].plot([r['history'] for r in rows],[r['past_gradient_cosine_mean'] for r in rows],ls,color=color,label=label+' · '+gpu)
                    axes[1].plot([r['history'] for r in rows],[r['old_evidence_energy_fraction'] for r in rows],ls,color=color)
        rows={r['history']:r for r in summary['sensitivity']}
        axes[1].plot(sorted(rows),[rows[h]['bayes_old_energy_fraction'] for h in sorted(rows)],'-o',color='black',label='Bayes')
        axes[0].set(ylabel='Cosine with Bayes input gradient',title='Sensitivity alignment; higher means more aligned')
        axes[1].set(ylabel='Fraction of squared sensitivity',title='Sensitivity to observations older than 512')
        for ax in axes:ax.set(xscale='log',xlabel='Observed history');ax.set_xticks([2048,8192,16384],['2k','8k','16k']);ax.grid(alpha=.2)
        axes[0].legend(fontsize=7);axes[1].legend();fig.suptitle('Past observations only: exclude fixed y0 and current observation; 16-series pilot')
        fig.tight_layout();fig.savefig(out/'sensitivity_results.png',dpi=180);plt.close(fig)
    summary['cross_hardware_predictions']=[]
    for key in styles:
        paths=[control/gpu/f'{key}_forward.npz' for gpu in rates]
        if all(p.exists() for p in paths):
            a,b=[np.load(p)['prediction'] for p in paths]
            summary['cross_hardware_predictions'].append(dict(model=key,max_abs=float(np.max(np.abs(a-b))),rms_difference=float(np.sqrt(np.mean((a-b)**2)))))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
