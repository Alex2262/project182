"""Complete the 20-checkpoint single-head probe comparison without changing selection."""
import argparse, csv, json, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
HEADS = [f'L{l}H{h}' for l in range(1,5) for h in range(1,5)]
SEEDS = [185,186,188,189,190]
CONTEXTS = [512,1024,2048,4096]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);args=ap.parse_args()
    old=ROOT/'results/2026-11-26-gdn-all-head-probes'
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch
    newplan=json.loads((control/'resolved_plan.json').read_text())
    oldplan=json.loads((old/'resolved_plan.json').read_text())
    out=ROOT/'results/2026-11-26-gdn-head-probes-five-seeds';out.mkdir(exist_ok=True)
    bases=[(old/'raw'/c['run_name'],False) for c in oldplan['configs']]+[(control/'artifacts'/c['run_name'],True) for c in newplan['configs']]
    panels={};records=[];summary=[];sources=[];reference=None
    for base,isnew in bases:
        m=json.loads((base/'manifest.json').read_text());c=m['config'];l=c['training']['lengths'][0];s=c['training']['seed']
        assert m['status']=='finished' and m['parameter_sha256_before']==m['parameter_sha256_after']
        assert c['probe']==oldplan['configs'][0]['probe']
        assert c['source_sha256']==oldplan['configs'][0]['source_sha256']
        with np.load(base/'probe_reference.npz') as z:r={k:z[k] for k in z.files}
        with np.load(base/'probe_predictions.npz') as z:p={k:z[k] for k in z.files}
        rm={x['key']:x for x in json.loads((base/'probe_metrics.json').read_text())}
        if reference is None:reference=r
        else:
            for key in ['theta','query','split','histories']:np.testing.assert_array_equal(reference[key],r[key])
            np.testing.assert_allclose(reference['posterior_mean'],r['posterior_mean'],atol=1e-12,rtol=0)
        test=r['split']=='test';assert test.sum()==512
        hs=r['histories'];q=r['query'][test];oracle=r['theta'][test,None]*q
        selected=[min(HEADS,key=lambda h:rm[f'matched_{h}_h{t}']['tune_coefficient_mse']) for t in hs]
        decoded=np.stack([p[f'matched_{h}_h{t}'][:,0] for h,t in zip(selected,hs)],1)*q
        modelerr=(r['model_prediction'][test]-oracle)**2;probeerr=(decoded-oracle)**2
        assert (l,s) not in panels;panels[l,s]=(modelerr.mean(0),probeerr.mean(0))
        ix=np.random.default_rng(261126).integers(0,512,(2000,512))
        ci=np.quantile(probeerr[ix,-1].mean(1)/modelerr[ix,-1].mean(1),[.025,.975])
        summary.append(dict(train_context=l,seed=s,selected_heads=selected,model_64k=float(modelerr[:,-1].mean()),probe_64k=float(probeerr[:,-1].mean()),probe_model_ratio=float(probeerr[:,-1].mean()/modelerr[:,-1].mean()),ratio_ci95=ci.tolist(),frozen_parameters=True,split_max_abs_difference=max(x['max_abs_difference'] for x in m['split_controls'])))
        for j,t in enumerate(hs):
            records.append(dict(training_length=l,seed=s,test_history=int(t),selected_head=selected[j],model_mse=float(modelerr[:,j].mean()),probe_mse=float(probeerr[:,j].mean()),bayes_mse=float(np.mean((r['posterior_mean'][test,j]*q[:,j]-oracle[:,j])**2))))
        if isnew:
            dst=out/'raw'/c['run_name'];dst.mkdir(parents=True,exist_ok=True)
            for f in base.iterdir():
                if f.is_file() and not f.name.endswith('.download'):shutil.copy2(f,dst/f.name)
            sources.append(str(dst.relative_to(ROOT)))
        else:sources.append(str(base.relative_to(ROOT)))
    assert set(panels)=={(l,s) for l in CONTEXTS for s in SEEDS}
    test=reference['split']=='test';bayes=((reference['posterior_mean'][test]*reference['query'][test]-reference['theta'][test,None]*reference['query'][test])**2).mean(0)
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#0072B2','#E69F00','#009E73','#CC79A7'];clabels=['512','1k','2k','4k']
    fig,axs=plt.subplots(2,3,figsize=(16,9.4),sharex=True,sharey=True)
    for ax,s in zip(axs.flat,SEEDS):
        for l,color in zip(CONTEXTS,colors):
            native,probe=panels[l,s]
            ax.plot(hs,native,'o-',color=color,lw=2,ms=3.5)
            ax.plot(hs,probe,'s--',color=color,lw=2,ms=3.5)
        ax.plot(hs,bayes,'k:',lw=2)
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_ylim(2e-6,1.5e-3)
        ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k'],rotation=35);ax.tick_params(axis='x',labelbottom=True)
        ax.set_title(f'Seed {s}',fontsize=15);ax.set_xlabel('Test history');ax.set_ylabel('Forecast MSE');ax.grid(axis='y',alpha=.2)
    key=axs.flat[-1];key.axis('off')
    handles=[Line2D([],[],color=color,lw=3,label=f'Trained on {label}') for color,label in zip(colors,clabels)]
    handles += [Line2D([],[],color='#444444',lw=2,marker='o',label='Original GDN'),Line2D([],[],color='#444444',lw=2,ls='--',marker='s',label='Best head probe'),Line2D([],[],color='black',lw=2,ls=':',label='Bayes')]
    key.legend(handles=handles,loc='upper left',frameon=False,fontsize=13,handlelength=3)
    key.text(.03,.13,'All four training lengths in every seed.\nAll panels use identical axis scales.\nLower forecast error is better.',transform=key.transAxes,fontsize=12,va='top',linespacing=1.6)
    fig.suptitle('Original GDN and best single-head probe across training histories',fontsize=19,y=.985)
    fig.text(.5,.035,'Error against the true conditional mean on the same 512 unseen probe-test series; GDN weights remain fixed.',ha='center',fontsize=11)
    fig.text(.5,.012,'Probe fitted and head selected separately at each test length using fitting/tuning series, never test labels.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.065,1,.95),h_pad=2)
    for ext in ['png','pdf']:fig.savefig(out/f'training_lengths_overlaid.{ext}',dpi=180)
    plt.close(fig)
    with (out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
    result=dict(status='finished',batch=args.batch,checkpoints=20,series=dict(fit=1024,tune=256,test=512),data_seed=930200000,results=sorted(summary,key=lambda x:(x['train_context'],x['seed'])),sources=sources)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    (out/'README.md').write_text('# Complete five-seed single-head probe comparison\n\nTwenty frozen GDN checkpoints: training histories 512, 1k, 2k, 4k and seeds 185, 186, 188, 189, 190. The six new 1k/2k checkpoint probes use exactly the original feature extraction, source hashes, fitting cohort, tuning cohort, test cohort, ridge grid and selection criterion.\n\nEach of 16 recurrent heads is probed independently at each of eight histories from 512 to 64k. The displayed head is selected separately at each history by tuning coefficient MSE. This is not selection by test forecast error. Coefficient fits target the Bayesian posterior mean, and forecasts multiply the decoded coefficient by the observed current y. Fits use 1024 series; tuning uses 256; evaluation uses 512 disjoint series.\n\nThe solid GDN curves here use the probe-test cohort, seed 930200000, not the repeatedly inspected training-validation cohort. The dashed curves require supervised fitting at the displayed history length; they are diagnostic decoders, not a training-free correction. Head identity may change with history. No residual, nonlinear, combined-head, or forecast-weighted probe has been added. Mean-only controls and fixed-512 readout transfer predictions are preserved in raw artifacts. Shuffled-label fits remain those in the earlier 14-checkpoint batch; no additional shuffled fits were launched.\n\nThe six new runs are in raw/. Earlier raw sources are listed in summary.json. The latter includes paired test-series bootstrap intervals for the 64k probe/model MSE ratio; these condition on the fitted probe and selected head.\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
