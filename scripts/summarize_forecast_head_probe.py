"""All-head probe comparison with tuning-selected heads and shuffled-fit-label controls."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parents[1]
HEADS=[f'L{l}H{h}' for l in range(1,5) for h in range(1,5)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);ap.add_argument('--shuffle-batch',required=True);a=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/a.batch;sc=ROOT/'outputs/forecast_reference_train_control'/a.shuffle_batch
    plan=json.loads((control/'resolved_plan.json').read_text());shuffleplan=json.loads((sc/'resolved_plan.json').read_text())
    smap={(c['training']['lengths'][0],c['training']['seed']):c for c in shuffleplan['configs']}
    out=ROOT/'results/2026-11-26-gdn-all-head-probes';out.mkdir(exist_ok=True)
    panels={};allrows=[];summaryrows=[];verification=[];reference=None
    for c in sorted(plan['configs'],key=lambda c:(c['training']['lengths'][0],c['training']['seed'])):
        l=c['training']['lengths'][0];s=c['training']['seed'];base=control/'artifacts'/c['run_name'];other=sc/'artifacts'/smap[l,s]['run_name']
        m=json.loads((base/'manifest.json').read_text());sm=json.loads((other/'manifest.json').read_text())
        assert m['status']==sm['status']=='finished'
        assert m['parameter_sha256_before']==m['parameter_sha256_after']==sm['parameter_sha256_before']==sm['parameter_sha256_after']
        with np.load(base/'probe_reference.npz') as z:r={k:z[k] for k in z.files}
        with np.load(other/'probe_reference.npz') as z:
            for k in ['theta','query','model_prediction','split']:np.testing.assert_array_equal(r[k],z[k])
            for k in ['posterior_mean','posterior_log_variance']:np.testing.assert_allclose(r[k],z[k],rtol=0,atol=1e-12)
        if reference is None:reference=r
        else:
            for k in ['theta','query','split']:np.testing.assert_array_equal(reference[k],r[k])
        with np.load(base/'probe_predictions.npz') as z:p={k:z[k] for k in z.files}
        with np.load(other/'probe_predictions.npz') as z:sp={k:z[k] for k in z.files}
        rows=json.loads((base/'probe_metrics.json').read_text());sr=json.loads((other/'probe_metrics.json').read_text());rm={x['key']:x for x in rows}
        permutation=np.load(other/'fitting_label_permutation.npy');assert np.array_equal(np.sort(permutation),np.arange(1024)) and not np.array_equal(permutation,np.arange(1024))
        test=r['split']=='test';assert test.sum()==512
        hs=r['histories'];chosen=[min(HEADS,key=lambda head:rm[f'matched_{head}_h{h}']['tune_coefficient_mse']) for h in hs]
        q=r['query'][test];oracle=r['theta'][test,None]*q;modelerrors=(r['model_prediction'][test]-oracle)**2
        selected=np.stack([p[f'matched_{head}_h{h}'][:,0] for head,h in zip(chosen,hs)],1);pe=(selected*q-oracle)**2
        h64=chosen[-1];scp=sp[f'shuffled_{h64}_h65536'][:,0];coefficient=r['posterior_mean'][test,-1]
        rng=np.random.default_rng(261126);idx=rng.integers(0,512,(1000,512));ci=np.quantile(pe[idx,-1].mean(1)/modelerrors[idx,-1].mean(1),[.025,.975])
        entry=dict(train_context=l,seed=s,selected_head_512=chosen[0],selected_head_64k=h64,long_selected_head_with_512_readout_mse=float(np.mean((p[f'short_{h64}_h65536'][:,0]*q[:,-1]-oracle[:,-1])**2)),model_64k=float(modelerrors[:,-1].mean()),probe_64k=float(pe[:,-1].mean()),probe_model_ratio=float(pe[:,-1].mean()/modelerrors[:,-1].mean()),ratio_ci95=ci.tolist(),coefficient_mse=rm[f'matched_{h64}_h65536']['coefficient_mse_vs_bayes'],shuffled_coefficient_mse=float(np.mean((scp-coefficient)**2)),mean_only_coefficient_mse=rm['mean_only_h65536']['coefficient_mse_vs_bayes'],selected_heads_by_history=chosen)
        summaryrows.append(entry);panels[l,s]=(r,p,sp,rm,test,chosen)
        for row in rows+sr:allrows.append(dict(train_context=l,seed=s,**row))
        verification.append(dict(train_context=l,seed=s,frozen_parameters=True,matched_control_states_and_predictions=True,split_max_difference=max(x['max_abs_difference'] for x in m['split_controls'])))
        for path in (base,other):
            dst=out/'raw'/path.name;dst.mkdir(parents=True,exist_ok=True)
            for f in path.iterdir():shutil.copy2(f,dst/f.name)
    assert len(panels)==14
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    hs=reference['histories'];x=np.arange(len(hs));labels=['512','1k','2k','4k','8k','16k','32k','64k']
    def savefig(fig,name,footer):
        fig.text(.5,.012,footer,ha='center',fontsize=10);fig.tight_layout(rect=(0,.055,1,.95))
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    keys=list(panels);heat=[]
    for l,s in keys:
        r,p,sp,rm,test,chosen=panels[l,s];oracle=r['theta'][test]*r['query'][test,-1];baseline=np.mean((r['model_prediction'][test,-1]-oracle)**2)
        heat.append([rm[f'matched_{head}_h65536']['forecast_mse']/baseline for head in HEADS])
    fig,ax=plt.subplots(figsize=(15,8.5));im=ax.imshow(heat,aspect='auto',norm=LogNorm(.01,100),cmap='RdBu_r')
    ax.set_xticks(np.arange(16),HEADS,rotation=45);ax.set_yticks(np.arange(14),[f'Train {l:,} · seed {s}' for l,s in keys])
    for j in [3.5,7.5,11.5]:ax.axvline(j,color='white',lw=2)
    for i,k in enumerate(keys):ax.scatter(HEADS.index(panels[k][5][-1]),i,marker='*',s=90,c='white',edgecolors='black',linewidths=.7)
    fig.colorbar(im,ax=ax,label='Probe forecast MSE / original GDN MSE · below 1 is better',extend='both')
    fig.suptitle('Every recurrent head · fresh test series · 64k observed history',fontsize=17)
    savefig(fig,'all_heads_64k','Each probe uses only one head. Stars select heads using tuning coefficient error, never test performance. Independent ridge fits at 64k.')
    fig,axs=plt.subplots(2,5,figsize=(19,8),sharex=True,sharey=True)
    for ri,l in enumerate([512,4096]):
        for ci,s in enumerate([185,186,188,189,190]):
            ax=axs[ri,ci];r,p,sp,rm,tst,chosen=panels[l,s];q=r['query'][tst];oracle=r['theta'][tst,None]*q
            original=((r['model_prediction'][tst]-oracle)**2).mean(0);pred=np.stack([p[f'matched_{head}_h{h}'][:,0] for head,h in zip(chosen,hs)],1)*q;err=(pred-oracle)**2
            ax.plot(x,original,'o-',label='Original GDN',color='tab:blue');ax.plot(x,err.mean(0),'o-',label='Tuning-selected head probe',color='tab:orange')
            ax.plot(x,((r['posterior_mean'][tst]*q-oracle)**2).mean(0),'k:',label='Bayes')
            ix=np.random.default_rng(261126).integers(0,512,(1000,512));lo,hi=np.quantile(err[ix].mean(1),[.025,.975],axis=0);ax.fill_between(x,lo,hi,color='tab:orange',alpha=.13)
            ax.set_title(f'Train {l:,} · seed {s}');ax.set_yscale('log');ax.set_xticks(x,labels,rotation=45);ax.grid(alpha=.2)
            if ri==1:ax.set_xlabel('Observed history')
            if ci==0:ax.set_ylabel('MSE vs oracle conditional mean')
    axs[0,0].legend(fontsize=9);fig.suptitle('Single-head decoding across five seeds at each training endpoint',fontsize=17)
    savefig(fig,'selected_head_history','Probe and head selection are fitted separately at each history length. Shading: test-series bootstrap 95% intervals; GDN weights stay frozen.')
    fig,ax=plt.subplots(figsize=(15,5.5))
    for field,label,color,marker in [('coefficient_mse','Correct-label probe','tab:orange','o'),('shuffled_coefficient_mse','Shuffled-fitting-label probe','tab:purple','s'),('mean_only_coefficient_mse','Mean-only (no state)','gray','x')]:
        ax.plot(np.arange(14),[e[field] for e in summaryrows],marker+'-',label=label,color=color)
    ax.set_xticks(np.arange(14),[f'{l:,}\ns{s}' for l,s in keys]);ax.set_xlabel('GDN training context and seed');ax.set_yscale('log');ax.set_ylabel('Coefficient MSE vs Bayesian estimate');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Does successful decoding depend on the state–label relationship?',fontsize=17)
    savefig(fig,'label_controls','64k only. Same tuning-selected head in both fits. Only fitting labels are shuffled; tuning and test labels remain correct. All predictions use unseen test series.')
    fig,axs=plt.subplots(2,5,figsize=(19,8),sharex=True,sharey=True)
    transfers=[]
    for ri,l in enumerate([512,4096]):
        for ci,s in enumerate([185,186,188,189,190]):
            ax=axs[ri,ci];r,p,sp,rm,tst,chosen=panels[l,s];q=r['query'][tst];oracle=r['theta'][tst,None]*q;head=chosen[0]
            fixed=np.stack([p[f'short_{head}_h{h}'][:,0] for h in hs],1)*q;matched=np.stack([p[f'matched_{head}_h{h}'][:,0] for h in hs],1)*q
            ax.plot(x,((fixed-oracle)**2).mean(0),'o-',label='Readout fitted only at 512',color='tab:purple');ax.plot(x,((matched-oracle)**2).mean(0),'o-',label='Same head, readout refitted per length',color='tab:orange')
            ax.plot(x,((r['posterior_mean'][tst]*q-oracle)**2).mean(0),'k:',label='Bayes');ax.set_yscale('log');ax.set_title(f'Train {l:,} · s{s} · {head}');ax.set_xticks(x,labels,rotation=45);ax.grid(alpha=.2)
            if ri==1:ax.set_xlabel('Observed history')
            if ci==0:ax.set_ylabel('MSE vs oracle conditional mean')
            transfers.append(dict(train_context=l,seed=s,head=head,fixed512_mse64=float(np.mean((fixed[:,-1]-oracle[:,-1])**2)),refit64_mse64=float(np.mean((matched[:,-1]-oracle[:,-1])**2))))
    axs[0,0].legend(fontsize=8);fig.suptitle('Can one head and its 512-fitted readout transfer to longer histories?',fontsize=17)
    savefig(fig,'head_readout_transfer','The head and regularization for the fixed readout are selected using only 512-history tuning data. GDN weights remain frozen.')
    scalar=[{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in allrows];fields=list(dict.fromkeys(k for row in scalar for k in row))
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(scalar)
    summary=dict(status='finished',batch=a.batch,shuffle_batch=a.shuffle_batch,checkpoints=14,heads_per_checkpoint=16,fit_series=1024,tuning_series=256,test_series=512,results=summaryrows,transfers=transfers,verification=verification,limitations=['Supervised diagnostic decoders; not test-time optimization on evaluation series.','Coefficient and log-variance targets derive from observed histories. Latent a is used only for scoring forecasts.','Forecasts explicitly multiply the decoded coefficient by the observed current y.','Head selection and regularization use tuning coefficient error, not test error.','Per-length probes are not a universal readout.','Single-head ridge probes have 8192 features and 1024 fitting series; success shows linear accessibility, failure does not show absence of information.','Shuffled fitting labels are one permutation, evaluated only at 64k. Tuning labels remain correct.','State retention and original-model causal use are distinct claims.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json');shutil.copy2(sc/'resolved_plan.json',out/'shuffle_plan.json')
    (out/'README.md').write_text('# Independent probes of all GDN recurrent heads\n\n14 frozen checkpoints: 512/4k training contexts with seeds 185,186,188,189,190; 1k/2k with seeds 185,186. All sixteen recurrent heads are probed individually using the unchanged linear ridge protocol. Data seed 930200000 gives 1024 fitting, 256 tuning and 512 independent test series, disjoint by series. No fitting uses test labels.\n\n## Figures\n\n- all_heads_64k: all-head error ratios; stars select a head using tuning coefficient error.\n- selected_head_history: original forecasts, tuning-selected probes fitted per length, and Bayes.\n- label_controls: correct versus shuffled fitting labels for the same selected head at 64k; mean-only ignores state.\n- head_readout_transfer: one head and readout selected at 512, then frozen across history lengths.\n\n## Interpretation limits\n\n'+ '\n'.join('- '+v for v in summary['limitations'])+'\n\nThe selected regularization grid remains 1e-7 through 1.0; no L1, group selection, or nonlinear probe was introduced. Bayesian posterior mean and log variance are separate regression targets. Their penalties are selected separately. Shuffled-label controls permute the 1024 fitting target pairs together, preserving true tuning/test targets, with permutation seed 930200001. Sources, reference arrays and predictions are in raw/. Full ridge weights remain in the personal Modal volume under the run names in the plans.\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
