"""Verify and visualize frozen terminal-head refits on a fresh paired cohort."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188,189,190]
CONTEXTS=[512,4096]
FITS=[512,4096,65536]
LABELS={512:'512',1024:'1k',2048:'2k',4096:'4k',8192:'8k',16384:'16k',32768:'32k',65536:'64k'}
COLORS={512:'#0072B2',4096:'#D55E00',65536:'#009E73'}

def plot_forecast_summary(rows, out):
    hs=np.array([512,1024,2048,4096,8192,16384,32768,65536])
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),sharey=True)
    for ax,l in zip(axes,CONTEXTS):
        curves=[('native','Original GDN','#333333')]+[(f'hidden_fit{f}_n4096',f'Head fitted at {LABELS[f]}',COLORS[f]) for f in FITS]+[('bayes','Bayes','#888888')]
        for key,label,color in curves:
            a=np.array([[float(next(x['forecast_mse'] for x in rows if int(x['training_length'])==l and int(x['seed'])==seed and int(x['test_history'])==t and x['decoder']==key)) for t in hs] for seed in SEEDS])
            ax.plot(hs,a.mean(0),'o-' if key!='bayes' else ':',color=color,label=label,lw=2,ms=4)
            if key!='bayes':ax.fill_between(hs,a.min(0),a.max(0),color=color,alpha=.08)
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,[LABELS[int(t)] for t in hs],rotation=30)
        ax.set_title(f'GDN backbone trained on {LABELS[l]}');ax.set_xlabel('Observed history at evaluation');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('MSE against true conditional mean')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=5,bbox_to_anchor=(.5,.91),fontsize=10)
    fig.suptitle('Refitting only the final linear head',fontsize=18,y=.99)
    fig.tight_layout(rect=(0,.08,1,.84))
    fig.text(.5,.025,'Mean of five model seeds; shading spans seeds. Same 2,048 fresh test series. Lower is better.',ha='center',fontsize=11)
    for ext in ['png','pdf']:fig.savefig(out/f'forecast_summary.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);args=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch
    plan=json.loads((control/'resolved_plan.json').read_text())
    out=ROOT/'results/2026-11-26-gdn-final-head-refits';out.mkdir(exist_ok=True)
    data={};rows=[];paired=[];fits=[];checks=[];ref=None
    for c in plan['configs']:
        base=control/'artifacts'/c['run_name']
        m=json.loads((base/'manifest.json').read_text())
        assert m['status']=='finished' and m['parameter_sha256_before']==m['parameter_sha256_after']
        assert m['number_of_fits']==18 and c['probe']['data_seed']==93030003
        r=dict(np.load(base/'probe_reference.npz'));p=dict(np.load(base/'probe_predictions.npz'))
        weights=dict(np.load(base/'refit_weights.npz'))
        assert r['split'].tolist()==['fit']*4096+['tune']*1024+['test']*2048
        if ref is None:ref=r
        else:
            for key in ['theta','query','bayes_forecast','histories','split']:
                np.testing.assert_array_equal(r[key],ref[key])
        hs=r['histories'];test=r['split']=='test';oracle=r['theta'][test,None]*r['query'][test]
        bayes=r['bayes_forecast'][test]
        native=r['model_prediction'][test];np.testing.assert_array_equal(native,p['native'])
        l,s=c['training']['lengths'][0],c['training']['seed']
        er={};bd={}
        for key,pred in p.items():
            assert pred.shape==(2048,8) and np.isfinite(pred).all()
            er[key]=(pred-oracle)**2;bd[key]=(pred-bayes)**2
            for j,t in enumerate(hs):
                rows.append(dict(training_length=l,seed=s,decoder=key,test_history=int(t),forecast_mse=float(er[key][:,j].mean()),bayes_distance=float(bd[key][:,j].mean())))
        for meta in json.loads((base/'fit_selection.json').read_text()):
            assert meta['fit_series'] in [1024,2048,4096]
            assert meta['selected_penalty'] in c['probe']['penalties']
            fits.append(dict(training_length=l,seed=s,**meta))
        ix=np.random.default_rng(c['probe']['bootstrap_seed']).integers(0,2048,(2000,2048))
        for family in ['hidden','calibration']:
            for f in FITS:
                key=f'{family}_fit{f}_n4096'
                for t in [512,16384,65536]:
                    j=list(hs).index(t);native_errors=er['native'][:,j];errors=er[key][:,j]
                    diffs=(native_errors-errors)[ix].mean(1)
                    ratios=errors[ix].mean(1)/native_errors[ix].mean(1)
                    paired.append(dict(training_length=l,seed=s,family=family,fit_history=f,test_history=t,
                        native_mse=float(native_errors.mean()),refit_mse=float(errors.mean()),refit_native_ratio=float(errors.mean()/native_errors.mean()),
                        improvement_ci95=np.quantile(diffs,[.025,.975]).tolist(),ratio_ci95=np.quantile(ratios,[.025,.975]).tolist()))
        data[l,s]={'error':er,'bayes_distance':bd}
        checks.append(dict(training_length=l,seed=s,cohort_sha256=m['cohort_sha256'],frozen=True,
            native_reproduction_max_abs=m['native_reproduction_max_abs'],streaming_checks=m['streaming_checks'],seconds=m['elapsed_seconds']))
        dst=out/'raw'/c['run_name'];dst.mkdir(parents=True,exist_ok=True)
        for file in base.iterdir():
            if file.is_file() and not file.name.endswith('.download'):shutil.copy2(file,dst/file.name)
    assert set(data)=={(l,s) for l in CONTEXTS for s in SEEDS}
    assert len({x['cohort_sha256'] for x in checks})==1
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def savefig(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    def decorate(ax):
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,[LABELS[int(t)] for t in hs],rotation=35)
        ax.grid(axis='y',alpha=.2);ax.set_xlabel('Observed history at evaluation')
    # Per seed preserves heterogeneous outcomes; same y scale across all panels.
    fig,axes=plt.subplots(5,2,figsize=(13,20),sharex=True,sharey=True)
    for i,s in enumerate(SEEDS):
        for j,l in enumerate(CONTEXTS):
            ax=axes[i,j];d=data[l,s]['error']
            ax.plot(hs,d['native'].mean(0),'o-',color='#333333',label='Original GDN',lw=2,ms=3)
            for f in FITS:
                ax.plot(hs,d[f'hidden_fit{f}_n4096'].mean(0),'o-',color=COLORS[f],label=f'Head fitted at {LABELS[f]}',lw=1.8,ms=3)
            ax.plot(hs,d['bayes'].mean(0),':',color='#888888',label='Bayes',lw=2)
            decorate(ax);ax.tick_params(axis='x',labelbottom=True)
            ax.set_title(f'Trained on {LABELS[l]} · seed {s}');ax.set_ylabel('MSE against true conditional mean')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=5,bbox_to_anchor=(.5,.975),fontsize=10)
    fig.suptitle('Refitting only the final linear head of frozen GDN',fontsize=17,y=.995)
    fig.tight_layout(rect=(0,.025,1,.95))
    fig.text(.5,.007,'Same 2,048 fresh test series; each head uses 4,096 fit and 1,024 tuning series at its labeled history.',ha='center')
    savefig(fig,'final_head_all_seeds')
    # Mean and min-max: describe seed variation rather than claiming a confidence band.
    fig,axes=plt.subplots(2,2,figsize=(13,9),sharex=True,sharey='row')
    for j,l in enumerate(CONTEXTS):
        for i,metric in enumerate(['error','bayes_distance']):
            ax=axes[i,j]
            curves=[('native','Original GDN','#333333')]+[(f'hidden_fit{f}_n4096',f'Head fitted at {LABELS[f]}',COLORS[f]) for f in FITS]
            if metric=='error':curves.append(('bayes','Bayes','#888888'))
            for key,label,color in curves:
                a=np.stack([data[l,s][metric][key].mean(0) for s in SEEDS])
                ax.plot(hs,a.mean(0),'o-' if key!='bayes' else ':',color=color,label=label,lw=2,ms=3)
                if key!='bayes':ax.fill_between(hs,a.min(0),a.max(0),color=color,alpha=.08)
            decorate(ax);ax.set_title(f'Backbone trained on {LABELS[l]}')
            ax.set_ylabel('MSE against true conditional mean' if metric=='error' else 'Squared distance to Bayesian forecast')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=5,bbox_to_anchor=(.5,.96),fontsize=10)
    fig.suptitle('Short-history and long-history final-head fitting',fontsize=17,y=.995)
    fig.tight_layout(rect=(0,.04,1,.92));fig.text(.5,.01,'Mean of five model seeds; shading spans seeds. Same 2,048 fresh test series. Lower is better.',ha='center')
    savefig(fig,'final_head_mean')
    fig,axes=plt.subplots(2,5,figsize=(18,6),sharex=True,sharey=True)
    ratios=[]
    for l in CONTEXTS:
        for s in SEEDS:
            d=data[l,s]['error'];ratios.append(np.array([d[f'hidden_fit{f}_n4096'].mean(0)/d['native'].mean(0) for f in FITS]))
    lim=max(1.,float(np.max(np.abs(np.log2(ratios)))))
    for ax,(l,s),ratio in zip(axes.flat,[(l,s) for l in CONTEXTS for s in SEEDS],ratios):
        im=ax.imshow(np.log2(ratio),aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
        ax.set_xticks(range(8),[LABELS[int(t)] for t in hs],rotation=45);ax.tick_params(labelbottom=True)
        ax.set_yticks(range(3),[LABELS[f] for f in FITS]);ax.set_title(f'Train {LABELS[l]} · seed {s}')
        ax.set_xlabel('Test history');ax.set_ylabel('Head fitting history')
        for k in range(3):
            for j in [0,3,7]:ax.text(j,k,f'{ratio[k,j]:.2g}×',ha='center',va='center',fontsize=8,color='black' if abs(np.log2(ratio[k,j]))<.6*lim else 'white')
    fig.suptitle('Refitted-head error / original GDN error · blue improves, red worsens',fontsize=16)
    fig.tight_layout(rect=(0,.04,.95,.94));cb=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.018,pad=.02);cb.set_label('log₂(error ratio); 0 = equal')
    savefig(fig,'fit_history_transfer')
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey='row')
    for i,t in enumerate([16384,65536]):
        jh=list(hs).index(t)
        for j,l in enumerate(CONTEXTS):
            ax=axes[i,j]
            native=np.mean([data[l,s]['error']['native'][:,jh].mean() for s in SEEDS])
            ax.axhline(native,color='#333333',label='Original GDN',lw=2)
            for f in FITS:
                ys=[np.mean([data[l,s]['error'][f'hidden_fit{f}_n{n}'][:,jh].mean() for s in SEEDS]) for n in [1024,2048,4096]]
                ax.plot([1024,2048,4096],ys,'o-',color=COLORS[f],label=f'Fit at {LABELS[f]}')
            ax.set_xscale('log',base=2);ax.set_xticks([1024,2048,4096],['1,024','2,048','4,096']);ax.set_yscale('log')
            ax.set_title(f'Train {LABELS[l]} · test {LABELS[t]}');ax.set_xlabel('Independent fitting series');ax.set_ylabel('Mean forecast MSE');ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=9);fig.suptitle('Final-head fitting-data check · means across five model seeds');fig.tight_layout()
    savefig(fig,'fitting_data_curve')
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
    for ax,l in zip(axes,CONTEXTS):
        for f in FITS:
            for family,style in [('hidden','-'),('calibration','--')]:
                a=np.stack([data[l,s]['error'][f'{family}_fit{f}_n4096'].mean(0) for s in SEEDS])
                ax.plot(hs,a.mean(0),style,color=COLORS[f],label=f'{LABELS[f]} · '+('hidden head' if family=='hidden' else 'scalar calibration'))
        ax.plot(hs,np.mean([data[l,s]['error']['native'].mean(0) for s in SEEDS],axis=0),'k:',label='Original GDN')
        decorate(ax);ax.set_title(f'Train {LABELS[l]}');ax.set_ylabel('Mean forecast MSE')
    axes[1].legend(fontsize=8);fig.suptitle('Full hidden-vector refit versus scalar output calibration');fig.tight_layout();savefig(fig,'calibration_control')
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    plot_forecast_summary(rows,out)
    summary=dict(status='finished',batch=args.batch,data_seed=93030003,checkpoints=10,series=dict(fit=4096,tune=1024,test=2048),
        paired_results=paired,verification=checks,fit_selections=fits,bootstrap='2,000 paired resamples of test series within checkpoint; conditional on fitted head and selected penalty')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    (out/'README.md').write_text('''# Frozen final linear-head refits

Ten frozen GDN checkpoints: training histories 512/4096, seeds 185/186/188/189/190, 2,500 training steps and 327.68M training positions. Fresh AR(1) data seed **93030003**, 4,096 fitting / 1,024 tuning / 2,048 test series, split by series identity and shared across checkpoints.

The exact 256-dimensional input to the native output layer is captured. Only a new affine forecast head is fitted, with no external query or coefficient factorization. Three independent fitting histories (512/4096/65536), each one endpoint per series. Every reader is evaluated at all eight histories 512 through 65536. Fitting and tuning for the short reader never use long-history labels or features. Bayes forecast targets provide denoised supervision; this is a representation diagnostic, not a replication of original noisy-target training.

Fit-only coordinate standardization (standard deviation floor 1e-6), unpenalized intercept, float64 SVD ridge. Objective mean squared error + lambda times squared standardized weight norm. Lambda 0 and 1e-8 through 10, selected on tuning error at fitting history. Main fits use 4,096 series; nested 1,024/2,048 fits check sample sensitivity. No test-based fallback or decoder selection. Scalar affine calibration uses identical splits and rules.

`final_head_all_seeds` preserves individual outcomes. `final_head_mean` shows mean and min/max across seeds for both oracle-mean error and squared distance to Bayes. `fit_history_transfer` shows error ratios to native GDN; below one improves. `fitting_data_curve` and `calibration_control` are supporting checks. Paired bootstrap intervals in summary.json condition on each fitted decoder and its tuning selection; they do not quantify training-seed uncertainty.

Released raw predictions, references, selected weights, fitting metadata, source snapshots, and resolved configurations support every figure. Complete hidden feature arrays remain on the personal Modal volume in each run directory as hidden_features.npz. No backbone parameters were changed. Checkpoint hashes, frozen-parameter hashes, shared cohort hashes, native-output reconstruction, and streamed/uninterrupted inference are checked.

Regenerate with `python scripts/summarize_forecast_final_head.py --batch '''+args.batch+'''` after fetching the run artifacts into outputs/forecast_reference_train_control.
''')
    print(json.dumps(dict(output=str(out),checkpoints=10,max_reproduction_difference=max(x['native_reproduction_max_abs'] for x in checks),elapsed_seconds=[round(x['seconds'],1) for x in checks]),indent=2))

if __name__=='__main__':main()
