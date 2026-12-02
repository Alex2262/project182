"""Validate and plot the approved frozen GDN alpha intervention sweep."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LENGTHS=[512,1024,2048,4096];SEEDS=[185,186]

def csvwrite(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);args=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch
    plan=json.loads((control/'resolved_plan.json').read_text());out=ROOT/'results/2026-11-25-gdn-alpha-interventions';out.mkdir(parents=True,exist_ok=True)
    groups={};rows=[];manifests=[];reference=None
    for c in plan['configs']:
        p=control/'artifacts'/c['run_name'];m=json.loads((p/'manifest.json').read_text());assert m['status']=='finished'
        assert m['parameter_sha256_before']==m['parameter_sha256_after'] and m['restored_predictions_exact']
        assert m['previous_endpoint_max_abs_difference']<=1e-6
        assert all(x['selected_layer_beta_exact'] and x['other_parameters_exact'] for x in m['intervention_checks'])
        manifests.append(m);key=(c['training']['lengths'][0],c['training']['seed'])
        with np.load(p/'reference.npz') as z:r={k:z[k] for k in z.files}
        if reference is None:reference=r
        else:
            for k in r:np.testing.assert_array_equal(r[k],reference[k])
        with np.load(p/'intervention_predictions.npz') as z:pred=z['prediction'];origins=z['origins'];names=z['variant_names'].tolist()
        assert pred.shape==(9,512,5) and np.isfinite(pred).all()
        errors=(pred-r['oracle'][None,:,:])**2;groups[key]=errors.mean(1)
        for v,variant in enumerate(c['intervention']['variants']):
            assert names[v]==variant['name']
            for j,t in enumerate(origins):
                delta=errors[v,:,j]-errors[0,:,j]
                rows.append(dict(train_context=key[0],seed=key[1],variant=names[v],layer=variant['layer'],multiplier=variant['multiplier'],origin=int(t),mse=float(errors[v,:,j].mean()),mse_ratio_to_baseline=float(errors[v,:,j].mean()/errors[0,:,j].mean()),error_minus_baseline=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(512))))
        target=out/'raw'/c['run_name'];target.mkdir(parents=True,exist_ok=True)
        for f in p.iterdir():
            if f.suffix in ('.py','.npz','.json'):shutil.copy2(f,target/f.name)
    assert set(groups)=={(l,s) for l in LENGTHS for s in SEEDS}
    csvwrite(out/'metrics.csv',rows);shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    bayes=((reference['bayes_mean']-reference['oracle'])**2).mean(0)
    aggregates=[];selected={}
    for l in LENGTHS:
        ys=np.stack([groups[l,s] for s in SEEDS]);avg=ys.mean(0)
        best=int(np.argmin(avg[:,-1]));selected[l]=best
        aggregates.append(dict(train_context=l,selected_variant=names[best],selection='Minimum mean 64k MSE on the current validation cohort, including unchanged control',baseline_mse_64k=float(avg[0,-1]),selected_mse_64k=float(avg[best,-1]),selected_ratio_64k=float(avg[best,-1]/avg[0,-1]),baseline_mse_512=float(avg[0,0]),selected_mse_512=float(avg[best,0]),seed_64k_ratios=(ys[:,best,-1]/ys[:,0,-1]).tolist()))
    summary=dict(status='finished',batch=args.batch,checkpoints=8,variants_per_checkpoint=9,seeds=SEEDS,origins=origins.tolist(),series=512,
        beta_rule_unchanged=True,all_parameters_restored=True,max_endpoint_difference=max(m['previous_endpoint_max_abs_difference'] for m in manifests),
        total_worker_seconds=sum(m['elapsed_seconds'] for m in manifests),selected=aggregates,
        caveats=['Exploratory selection on repeatedly inspected validation series; no independent confirmation cohort.',
                 'Each intervention scales alpha at every position in all four heads of one layer; downstream hidden states and gate activations may change.',
                 'Alpha changes both decay of the existing state and the effective error used for associative updating; no claim that memory lifetime alone explains effects.',
                 'Training contexts have equal tokens and optimizer steps but different independent sequence batch sizes.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    labels=[f'L{v["layer"]}: '+('slower decay (0.5)' if v['multiplier']==.5 else 'faster decay (2)') for v in c['intervention']['variants'][1:]]
    def savefig(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    for origin,name in [(65536,'alpha_64k'),(512,'alpha_512')]:
        j=list(origins).index(origin);fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
        ratios=np.stack([np.stack([groups[l,s][1:,j]/groups[l,s][0,j] for l in LENGTHS],1) for s in SEEDS])
        for a,s,r in zip(axes,SEEDS,ratios):
            im=a.imshow(np.log2(r),cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
            for row in range(8):
                for col in range(4):a.text(col,row,f'{r[row,col]:.2f}×',ha='center',va='center',fontsize=10,color='white' if abs(np.log2(r[row,col]))>1.25 else 'black')
            a.set_xticks(range(4),['512','1k','2k','4k']);a.set_yticks(range(8),labels);a.set_xlabel('Training context');a.set_title(f'Seed {s}')
        bar=fig.colorbar(im,ax=axes,shrink=.75,ticks=[-2,-1,0,1,2]);bar.ax.set_yticklabels(['0.25×','0.5×','1×','2×','4×']);bar.set_label('MSE / unchanged-model MSE (colors clipped)')
        fig.suptitle(f'Alpha interventions at {origin:,} history · lower is better\nBlue improves accuracy; red worsens it; 1× means no change',fontsize=14)
        savefig(fig,name)
    # Show per-seed curves for one shared selection per training context, not different seed winners.
    fig,axes=plt.subplots(2,4,figsize=(15,8),sharex=True,sharey=True)
    for col,l in enumerate(LENGTHS):
        best=selected[l]
        for row,s in enumerate(SEEDS):
            a=axes[row,col];y=groups[l,s]
            a.plot(origins,y[0],color='black',marker='o',label='Unchanged')
            if best:
                a.plot(origins,y[best],color='tab:blue',marker='o',label=names[best].replace('_',' '))
            a.plot(origins,bayes,color='gray',ls=':',label='Bayes')
            a.set_xscale('log',base=2);a.set_yscale('log');a.set_xticks(origins,['512','2k','8k','16k','64k'],rotation=35);a.grid(alpha=.2)
            a.set_title(f'Train {l:,} · seed {s}');a.legend(fontsize=8)
            if col==0:a.set_ylabel('MSE against true conditional mean')
            if row==1:a.set_xlabel('Evaluation history')
    fig.suptitle('Best mean-64k setting per training context, shown separately for both seeds\nSelected on this validation cohort; short-history outcomes are also shown',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.92]);savefig(fig,'selected_history')
    fig,axes=plt.subplots(4,4,figsize=(16,13),sharex=True,sharey=True)
    for row,l in enumerate(LENGTHS):
        ys=np.stack([groups[l,s] for s in SEEDS])
        for col,layer in enumerate(range(1,5)):
            a=axes[row,col]
            for v,color,label in [(0,'black','Unchanged'),(1+2*col,'tab:blue','Slower decay ×0.5'),(2+2*col,'tab:orange','Faster decay ×2')]:
                y=ys[:,v];a.plot(origins,y.mean(0),color=color,marker='.',label=label);a.fill_between(origins,y.min(0),y.max(0),color=color,alpha=.1)
            a.set_xscale('log',base=2);a.set_yscale('log');a.set_xticks(origins,['512','2k','8k','16k','64k'],rotation=35);a.grid(alpha=.2);a.set_title(f'Train {l:,} · layer {layer}')
            if col==0:a.set_ylabel('Conditional-mean MSE')
            if row==3:a.set_xlabel('Evaluation history')
    handles,labels_=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels_,loc='upper center',ncol=3,bbox_to_anchor=(.5,.96))
    fig.suptitle('All alpha interventions · mean and range of two seeds · beta rule unchanged',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.93]);savefig(fig,'all_history')
    (out/'README.md').write_text('''# Frozen GDN alpha interventions

Eight checkpoints: training contexts 512, 1024, 2048, 4096, seeds 185 and 186. Each checkpoint is evaluated unchanged and with alpha raised to 0.5 or 2 in each of its four layers separately. All heads of the selected layer are affected at every position. No optimizer steps are taken.

The implementation temporarily adds log(c) to the selected layer's A_log, then restores it exactly. Other parameters, including beta projections, are unchanged. Downstream beta activations can respond to changed hidden states. Checks verify the intended log-alpha multiplier, exact selected-layer beta inputs, unchanged other parameters, exact restoration, and reproduction of prior 64k control predictions.

Evaluation uses the same 512 AR(1) validation series, seed 920000000, at histories 512, 2048, 8192, 16384, 65536. Every history is a fresh forward pass. The metric is MSE against a*y_t. Noisy-target MSE additionally includes innovation variance 0.25.

- alpha_64k and alpha_512 show intervention MSE divided by each unchanged checkpoint's MSE. Blue is better, red is worse; annotations are unclipped ratios.
- selected_history chooses the best mean 64k setting across the two seeds for each training context (including control) and shows the same choice for both seeds. This is exploratory validation selection, not independently confirmed improvement.
- all_history shows every setting, with means and min/max seed ranges.
- metrics.csv contains per-seed errors and paired per-series standard errors of error differences. These standard errors do not measure training-seed uncertainty.
- raw contains predictions, references, resolved configurations, source snapshots, and validation checks.

No beta interventions, retraining, commits, or pushes were performed for this sweep.
''')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
