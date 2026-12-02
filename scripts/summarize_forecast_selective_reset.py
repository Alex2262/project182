"""Validate and plot the frozen GDN selective memory reset experiment."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LENGTHS=[512,1024,2048,4096];SEEDS=[185,186]

def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);args=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch;plan=json.loads((control/'resolved_plan.json').read_text())
    out=ROOT/'results/2026-11-26-gdn-selective-reset';out.mkdir(parents=True,exist_ok=True)
    groups={};rows=[];manifests=[];ref0=None;paired={}
    for c in plan['configs']:
        p=control/'artifacts'/c['run_name'];m=json.loads((p/'manifest.json').read_text());assert m['status']=='finished'
        assert m['parameter_sha256_before']==m['parameter_sha256_after'] and m['selective_reset_checks_passed']
        assert m['previous_full_max_abs_difference']<=1e-6 and m['previous_fresh_max_abs_difference']<=1e-6
        manifests.append(m);key=(c['training']['lengths'][0],c['training']['seed'])
        with np.load(p/'reference.npz') as z:ref={k:z[k] for k in z.files}
        if ref0 is None:ref0=ref
        else:
            for k in ref:np.testing.assert_array_equal(ref[k],ref0[k])
        with np.load(p/'reset_predictions.npz') as z:pred=z['prediction'];names=z['conditions'].tolist();unsplit=z['uninterrupted'];zero=z['all_states_zero']
        assert pred.shape==(512,23) and np.isfinite(pred).all()
        err=(pred-ref['oracle'][:,None])**2;groups[key]=err.mean(0);paired[key]=err-err[:,0,None]
        assert np.mean((pred[:,0]-unsplit)**2)<.01*np.mean((unsplit-ref['oracle'])**2)
        assert np.mean((zero-pred[:,-1])**2)<.01*err[:,-1].mean()
        for j,v in enumerate(c['reset']['conditions']):
            assert names[j]==v['name'];delta=paired[key][:,j]
            rows.append(dict(train_context=key[0],seed=key[1],condition=v['name'],kind=v['kind'],layer=v.get('layer',0),head=v.get('head',0),mse=float(err[:,j].mean()),mse_ratio_to_carry=float(err[:,j].mean()/err[:,0].mean()),error_minus_carry=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(512))))
        target=out/'raw'/c['run_name'];target.mkdir(parents=True,exist_ok=True)
        for f in p.iterdir():
            if f.suffix in ('.json','.npz','.py'):shutil.copy2(f,target/f.name)
    assert set(groups)=={(l,s) for l in LENGTHS for s in SEEDS}
    write_csv(out/'metrics.csv',rows);shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    summary=dict(status='finished',batch=args.batch,query=65536,split=61440,suffix=4096,series=512,seeds=SEEDS,conditions_per_checkpoint=23,
        all_model_parameters_unchanged=True,max_previous_full_difference=max(m['previous_full_max_abs_difference'] for m in manifests),
        max_previous_fresh_difference=max(m['previous_fresh_max_abs_difference'] for m in manifests),
        split_controls=[dict(train_context=m['config']['training']['lengths'][0],seed=m['config']['training']['seed'],**m['split_control']) for m in manifests],
        zero_all_controls=[dict(train_context=m['config']['training']['lengths'][0],seed=m['config']['training']['seed'],**m['zero_all_control']) for m in manifests],
        total_worker_seconds=sum(m['elapsed_seconds'] for m in manifests),results=[],selected_heads=[],
        caveats=['Same repeatedly inspected validation cohort; any best-head selection is exploratory.',
                 'Other states retain old information and can feed it into the reset head during the last 4k; this is not a strict per-head information horizon.',
                 'Head labels identify indices within each checkpoint, not guaranteed identical functions across checkpoints.',
                 'Single-head and whole-layer reset effects need not add linearly.',
                 'Near-zero effects after 4k recovery do not prove a head or layer was unimportant earlier.'])
    for l in LENGTHS:
        ys=np.stack([groups[l,s] for s in SEEDS]);avg=ys.mean(0)
        best=int(np.argmin(avg[:17]))
        summary['selected_heads'].append(dict(train_context=l,condition=names[best],selection='Smallest two-seed mean MSE among unchanged carry and single-head resets',mean_ratio_to_carry=float(avg[best]/avg[0]),seed_ratios=(ys[:,best]/ys[:,0]).tolist()))
        for j,name in enumerate(names):summary['results'].append(dict(train_context=l,condition=name,mse=float(avg[j]),ratio_of_mean_mse=float(avg[j]/avg[0]),seed_mse=ys[:,j].tolist(),seed_ratios=(ys[:,j]/ys[:,0]).tolist()))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def savefig(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    def heatmap(indices,labels,title,filename,height):
        fig,axes=plt.subplots(1,2,figsize=(12,height),layout='constrained')
        for ax,s in zip(axes,SEEDS):
            ratio=np.stack([groups[l,s][indices]/groups[l,s][0] for l in LENGTHS],1)
            im=ax.imshow(np.log2(ratio),cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
            for i in range(len(indices)):
                for j in range(4):ax.text(j,i,f'{ratio[i,j]:.2f}×',ha='center',va='center',fontsize=10,color='white' if abs(np.log2(ratio[i,j]))>.65 else 'black')
            ax.set_xticks(range(4),['512','1k','2k','4k']);ax.set_yticks(range(len(indices)),labels);ax.set_title(f'Seed {s}');ax.set_xlabel('Training context')
            if len(indices)==16:
                for k in [3.5,7.5,11.5]:ax.axhline(k,color='gray',lw=1)
        bar=fig.colorbar(im,ax=axes,shrink=.7,ticks=[-1,0,1]);bar.ax.set_yticklabels(['0.5×','1×','2×']);bar.set_label('MSE / normal-carry MSE (colors clipped)')
        fig.suptitle(title+'\nReset after 60k, predict after 4k recovery · blue is better; red is worse',fontsize=14)
        savefig(fig,filename)
    heatmap(list(range(1,17)),[f'Layer {l}, head {h}' for l in range(1,5) for h in range(1,5)],'Individual-head resets at the same 64k query','head_effects',9)
    heatmap(list(range(17,23)),[f'Reset layer {l}' for l in range(1,5)]+['Reset all recurrent state','Fresh latest-4k replay'],'Whole-layer resets and controls at the same 64k query','layer_effects',5.5)
    # A fixed displayed head is selected by the pooled error reduction and explicitly labeled exploratory.
    pooled=np.stack([groups[l,s]/groups[l,s][0] for l in LENGTHS for s in SEEDS]).mean(0)
    head=1+int(np.argmin(pooled[1:17]));head_name=names[head]
    layer=int(head_name[1]);layer_index=names.index(f'layer{layer}')
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,s in zip(axes,SEEDS):
        for index,color,marker,ls,label in [(0,'black','o','-','Normal carry'),(head,'tab:blue','o','-',f'Reset {head_name}'),(layer_index,'tab:cyan','s','--',f'Reset whole layer {layer}'),(21,'tab:orange','^','--','Reset all recurrent'),(22,'tab:red','x',':','Fresh latest 4k')]:
            ax.plot(range(4),[1e4*groups[l,s][index] for l in LENGTHS],color=color,marker=marker,ls=ls,label=label)
        ax.set_xticks(range(4),['512','1k','2k','4k']);ax.set_xlabel('Training context');ax.set_title(f'Seed {s}');ax.grid(alpha=.2);ax.legend(fontsize=9)
    axes[0].set_ylabel(r'MSE against true conditional mean ($\times 10^{-4}$)');fig.suptitle('Accuracy at a fixed 64k query · unchanged weights and gates',fontsize=14)
    fig.text(.5,.015,f'{head_name} selected for display by lowest average single-head error ratio across these eight checkpoints; exploratory.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.84,wspace=.12);savefig(fig,'reset_accuracy')
    summary['displayed_head']=head_name;(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'README.md').write_text('''# Selective recurrent-state resets

Four training contexts (512, 1024, 2048, 4096), two seeds (185, 186), frozen 4-layer width-256 GDN checkpoints. No optimizer or gate interventions.

Every condition predicts at transition 65536 on the same 512 validation series (seed 920000000). The split is at 61440, followed by 4096 ordinary transitions. Each condition receives an independent clone of the same prefix cache. The selective intervention zeros one recurrent head matrix, or all head matrices in one layer; convolution caches and other recurrent states remain intact. Controls carry all state, clear all recurrent state while preserving convolution caches, or replay the latest 4096 tokens with no prefix cache.

Additional implementation checks compare uninterrupted full history with split carry, and fully zeroed recurrent/convolution state with fresh replay. Source and cache shapes are saved; assertions verify only the selected state entries change and model parameters are unchanged. Metrics use the matched split-carry prediction as the denominator.

- head_effects: 16 individual-head reset error ratios, separately for both seeds.
- layer_effects: whole-layer resets and replay controls. Ratios below 1 improve accuracy.
- reset_accuracy: absolute MSE for the most informative displayed head and controls. The head is selected exploratorily on these same validation series.
- metrics.csv: per-seed MSE, error ratios, paired per-series differences and standard errors. Standard errors do not quantify variation across training seeds.
- raw: predictions, references, cache norms, exact configs, checks and source snapshots.

A reset head can receive old information from other retained states. No change after 4k recovery does not show that the head was unimportant earlier. Head indices need not have the same function across checkpoints. The training contexts match total positions and optimizer steps but use different independent-sequence batch sizes. Confirm any selected result on fresh evaluation series before making a general claim.
''')
    print(json.dumps({k:summary[k] for k in ['status','batch','total_worker_seconds','max_previous_full_difference','max_previous_fresh_difference','selected_heads','displayed_head','split_controls','zero_all_controls']},indent=2))
if __name__=='__main__':main()
