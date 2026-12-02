"""Plot held-out frozen-state probe results; no model training or GPU calls."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.loads((control/'resolved_plan.json').read_text())
    out=ROOT/'results/2026-11-26-gdn-state-probes';out.mkdir(exist_ok=True)
    panels={};rows=[]
    for c in plan['configs']:
        base=control/'artifacts'/c['run_name'];m=json.loads((base/'manifest.json').read_text())
        assert m['status']=='finished', (c['run_name'],m['status'])
        assert m['parameter_sha256_before']==m['parameter_sha256_after']
        with np.load(base/'probe_reference.npz') as z:r={k:z[k] for k in z.files}
        with np.load(base/'probe_predictions.npz') as z:pred={k:z[k] for k in z.files}
        test=r['split']=='test';assert test.sum()==512 and (r['split']=='fit').sum()==1024 and (r['split']=='tune').sum()==256
        length=c['training']['lengths'][0];seed=c['training']['seed'];panels[length,seed]=(r,pred,test)
        dst=out/'raw'/c['run_name'];dst.mkdir(parents=True,exist_ok=True)
        for f in base.iterdir():shutil.copy2(f,dst/f.name)
        for row in json.loads((base/'probe_metrics.json').read_text()):rows.append(dict(train_context=length,seed=seed,**row))
    assert len(panels)==8
    hs=next(iter(panels.values()))[0]['histories'];x=np.arange(len(hs));labels=['512','1k','2k','4k','8k','16k','32k','64k']
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def axes_grid(title,ylabel):
        fig,axs=plt.subplots(2,4,figsize=(17,8),sharex=True,sharey=True)
        for ri,seed in enumerate((185,186)):
            for ci,l in enumerate((512,1024,2048,4096)):
                ax=axs[ri,ci];ax.set_title(f'Train {l:,} · seed {seed}');ax.set_yscale('log');ax.grid(alpha=.2)
                ax.set_xticks(x,labels,rotation=45)
                if ci==0:ax.set_ylabel(ylabel)
                if ri==1:ax.set_xlabel('Observed history')
        fig.suptitle(title,fontsize=17);return fig,axs
    def finish(fig,name,foot):
        fig.text(.5,.012,foot,ha='center',fontsize=10);fig.tight_layout(rect=(0,.05,1,.95))
        for ext in ('png','pdf'):fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    fig,axs=axes_grid('How much predictive information is linearly accessible in the recurrent state?','MSE against oracle conditional mean')
    endpoints=[]
    for (l,s),(r,p,tst) in panels.items():
        ax=axs[s-185,[512,1024,2048,4096].index(l)];q=r['query'][tst];oracle=r['theta'][tst,None]*q
        model=((r['model_prediction'][tst]-oracle)**2).mean(0);bayes=((r['posterior_mean'][tst]*q-oracle)**2).mean(0)
        decoded=np.stack([p[f'matched_all_h{h}'][:,0] for h in hs],1)*q;errors=(decoded-oracle)**2;pm=errors.mean(0)
        ax.plot(x,model,'o-',label='Original GDN',color='tab:blue');ax.plot(x,pm,'--',label='Probe: all recurrent states',color='gray');ax.plot(x,bayes,'k:',label='Full-history Bayes')
        head='L4H4' if s==185 else 'L4H2'
        hp=np.stack([p[f'matched_{head}_h{h}'][:,0] for h in hs],1)*q;errors=(hp-oracle)**2
        ax.plot(x,errors.mean(0),'o-',color='tab:orange',label=f'Probe: {head}')
        rng=np.random.default_rng(261126);idx=rng.integers(0,len(q),(1000,len(q)));lo,hi=np.quantile(errors[idx].mean(1),[.025,.975],axis=0);ax.fill_between(x,lo,hi,color='tab:orange',alpha=.13)
        endpoints.append(dict(train_context=l,seed=s,model_64k=float(model[-1]),probe_64k=float(pm[-1]),bayes_64k=float(bayes[-1]),model_512=float(model[0]),probe_512=float(pm[0]),target_head=head,head_probe_64k=float(errors[:,-1].mean()),head_probe_512=float(errors[:,0].mean())))
    axs[0,0].legend(fontsize=9);axs[1,0].legend(fontsize=9)
    finish(fig,'state_information','1024 fit / 256 tuning / 512 fresh test series. Probes fitted separately at each length. Target heads chosen from earlier resets. Shading: test-series bootstrap 95% intervals.')
    fig,axs=axes_grid('All-state linear probe · transfer across history lengths','MSE against oracle conditional mean')
    for (l,s),(r,p,tst) in panels.items():
        ax=axs[s-185,[512,1024,2048,4096].index(l)];q=r['query'][tst];oracle=r['theta'][tst,None]*q
        for key,label,color in [('matched','Fitted separately at each length','tab:orange'),('short','Fitted only at 512','tab:purple'),('mixed','Fitted on mixed lengths','tab:green')]:
            pred=np.stack([p[f'{key}_all_h{h}'][:,0] for h in hs],1)*q
            ax.plot(x,((pred-oracle)**2).mean(0),'o-',label=label,color=color)
        ax.plot(x,((r['posterior_mean'][tst]*q-oracle)**2).mean(0),'k:',label='Full-history Bayes')
    axs[0,0].legend(fontsize=8)
    finish(fig,'readout_transfer','Mixed-length fit uses 512, 2k, 8k and 32k, with one length per fitting series. Each protocol has the same number of fitting and tuning series.')
    fig,axs=plt.subplots(2,4,figsize=(18,9),sharex=True,sharey=True)
    names=['all','layer1','layer2','layer3','layer4','L4H1','L4H2','L4H3','L4H4','recent']
    for (l,s),(r,p,tst) in panels.items():
        ax=axs[s-185,[512,1024,2048,4096].index(l)];q=r['query'][tst];oracle=r['theta'][tst,None]*q
        base=((r['model_prediction'][tst]-oracle)**2).mean(0)
        vals=[]
        for name in names:
            pred=np.stack([p[f'matched_{name}_h{h}'][:,0] for h in hs],1)*q;vals.append(((pred-oracle)**2).mean(0)/base)
        im=ax.imshow(vals,aspect='auto',norm=LogNorm(.01,100),cmap='RdBu_r');ax.set_title(f'Train {l:,} · seed {s}');ax.set_xticks(x,labels,rotation=45);ax.set_yticks(np.arange(len(names)),names)
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Probe forecast MSE / original GDN MSE; below 1 is better',shrink=.75)
    fig.suptitle('Where is the coefficient linearly decodable?',fontsize=17)
    fig.text(.45,.015,'Separate ridge probes per length and feature group. Different feature dimensions; held-out comparisons measure accessible information, not causal use.',ha='center',fontsize=10)
    fig.subplots_adjust(top=.91,bottom=.09,left=.07,right=.8,hspace=.25,wspace=.12)
    for ext in ('png','pdf'):fig.savefig(out/f'layer_head_information.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=axes_grid('All-state linear probe · posterior uncertainty','MSE in log posterior variance')
    for (l,s),(r,p,tst) in panels.items():
        ax=axs[s-185,[512,1024,2048,4096].index(l)];truth=r['posterior_log_variance'][tst]
        for key,label,color in [('matched','Fitted separately at each length','tab:orange'),('short','Fitted only at 512','tab:purple'),('mixed','Fitted on mixed lengths','tab:green')]:
            yp=np.stack([p[f'{key}_all_h{h}'][:,1] for h in hs],1);ax.plot(x,((yp-truth)**2).mean(0),'o-',label=label,color=color)
        fit=r['split']=='fit';const=r['posterior_log_variance'][fit].mean(0);ax.plot(x,((truth-const)**2).mean(0),'k:',label='Per-length constant from fit set')
    axs[0,0].legend(fontsize=8);finish(fig,'uncertainty_probe','Auxiliary probe target is log posterior variance; low error alone does not show that the GDN uses uncertainty.')
    fig,axs=plt.subplots(2,4,figsize=(16,8),sharex=True,sharey=True)
    for (l,s),(r,p,tst) in panels.items():
        ax=axs[s-185,[512,1024,2048,4096].index(l)]
        for h,color in [(512,'tab:blue'),(4096,'tab:orange'),(65536,'tab:green')]:
            j=int(np.flatnonzero(hs==h)[0]);truth=r['posterior_mean'][tst,j];decoded=p[f'matched_all_h{h}'][:,0]
            ax.scatter(truth,decoded,s=6,alpha=.25,color=color,label=f'{h:,} history')
        ax.plot([-.95,.95],[-.95,.95],'k:',lw=1);ax.set_title(f'Train {l:,} · seed {s}');ax.grid(alpha=.15)
        if s==186:ax.set_xlabel('Bayesian coefficient estimate')
        if l==512:ax.set_ylabel('State-decoded coefficient')
    axs[0,0].legend(fontsize=9);fig.suptitle('Coefficient decoding on fresh test series',fontsize=17)
    finish(fig,'coefficient_scatter','Per-history probes; identity line indicates perfect agreement with the Bayesian estimate. Broad agreement can coexist with consequential small errors.')
    scalar=[{k:v for k,v in row.items() if not isinstance(v,(list,dict))} for row in rows]
    keys=list(dict.fromkeys(k for row in scalar for k in row))
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(scalar)
    summary=dict(status='finished',batch=a.batch,endpoints=endpoints,checkpoints=8,fit_series=1024,tuning_series=256,test_series=512,limitations=['Readout receives supervised Bayesian targets and explicitly forms a_hat times observed y; not a zero-training forecasting method.','Linear accessibility does not establish causal use; a failed probe does not establish absent information.','Recurrent matrices only; convolution caches are excluded.','Per-length probes specialize to the evaluation history length.','Uncertainty bands cover test-series sampling, not fitting-set or model-seed variation.','131072 raw recurrent features and 1024 fit series; limited probe data can constrain performance.', 'Adding features can worsen a fitted probe through estimation and regularization effects; it cannot remove information from the underlying state.', 'Many fits select the lowest tested penalty; the probe hyperparameter search is finite.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    (out/'README.md').write_text('# Frozen recurrent-state probing\n\n'+ '\n'.join('- '+x for x in summary['limitations'])+'\n\nRidge probes use all recurrent matrix entries, centered using fitting-series means and normalized by a single fitting RMS per head. Penalties are selected on 256 separate tuning series. Posterior-mean and log-variance targets are functions of observed histories, without using true latent coefficients. The latent coefficient is used only for evaluation. The frozen models receive no optimization.\n\nMain plot: state_information.png. Cross-length comparison: readout_transfer.png. Layer/head localization: layer_head_information.png. All numerical predictions and source snapshots are in raw/. Fitted ridge weights remain in the personal Modal artifact volume under each listed run. Raw states were temporary and can be regenerated from the checkpoint and data seed.\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
