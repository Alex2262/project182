"""Fresh-cohort confirmation and exploratory reset-position curves."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LENGTHS=[512,1024,2048,4096];SEEDS=[185,186]

def csvwrite(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);args=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch;plan=json.loads((control/'resolved_plan.json').read_text())
    out=ROOT/'results/2026-11-26-gdn-reset-positions-fresh';out.mkdir(parents=True,exist_ok=True)
    previous={}
    with (ROOT/'results/2026-11-26-gdn-selective-reset/metrics.csv').open() as f:
        for r in csv.DictReader(f):previous[int(r['train_context']),int(r['seed']),r['condition']]=float(r['mse_ratio_to_carry'])
    groups={};intervals={};rows=[];confirm=[];manifests=[];ref0=None
    # Paired nonparametric bootstrap over independent series, preserving each model/control pairing.
    weights=np.random.default_rng(261126).multinomial(512,np.full(512,1/512),size=1000)/512
    for c in plan['configs']:
        p=control/'artifacts'/c['run_name'];m=json.loads((p/'manifest.json').read_text());assert m['status']=='finished'
        assert m['parameter_sha256_before']==m['parameter_sha256_after'] and m['selective_checks_passed']
        manifests.append(m);key=(c['training']['lengths'][0],c['training']['seed'])
        with np.load(p/'reference.npz') as z:ref={k:z[k] for k in z.files}
        if ref0 is None:ref0=ref
        else:
            for k in ref:
                if k.startswith('bayes'):np.testing.assert_allclose(ref[k],ref0[k],rtol=0,atol=1e-12)
                else:np.testing.assert_array_equal(ref[k],ref0[k])
        with np.load(p/'position_predictions.npz') as z:pred=z['prediction'];uninterrupted=z['uninterrupted'];windows=z['windows'];names=z['conditions'].tolist()
        assert pred.shape==(512,8,5) and np.isfinite(pred).all()
        errors=(pred-ref['oracle'][:,None,None])**2;mean=errors.mean(0);groups[key]=mean
        boot=np.einsum('bi,iwc->bwc',weights,errors,optimize=False)
        assert np.isfinite(boot).all() and (boot[:,:,0]>0).all()
        ratio_boot=boot/boot[:,:,:1];interval=np.quantile(ratio_boot,[.025,.975],axis=0);intervals[key]=interval
        for j,w in enumerate(windows):
            assert np.mean((pred[:,j,0]-uninterrupted)**2)<.01*np.mean((uninterrupted-ref['oracle'])**2)
            for k,name in enumerate(names):
                delta=errors[:,j,k]-errors[:,j,0]
                row=dict(train_context=key[0],seed=key[1],window=int(w),split=65536-int(w),condition=name,mse=float(mean[j,k]),mse_ratio_to_carry=float(mean[j,k]/mean[j,0]),ratio_ci_low=float(interval[0,j,k]),ratio_ci_high=float(interval[1,j,k]),error_minus_carry=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(512)))
                rows.append(row)
                if w==4096 and name in ('L4H2','L4H4','all_recurrent','fresh_window'):
                    old_name='fresh_4k' if name=='fresh_window' else name
                    confirm.append(dict(train_context=key[0],seed=key[1],condition=name,old_ratio=previous[key[0],key[1],old_name],fresh_ratio=row['mse_ratio_to_carry'],fresh_ci_low=row['ratio_ci_low'],fresh_ci_high=row['ratio_ci_high']))
        target=out/'raw'/c['run_name'];target.mkdir(parents=True,exist_ok=True)
        for f in p.iterdir():
            if f.suffix in ('.py','.json','.npz'):shutil.copy2(f,target/f.name)
    assert set(groups)=={(l,s) for l in LENGTHS for s in SEEDS}
    csvwrite(out/'metrics.csv',rows);csvwrite(out/'confirmation_4k.csv',confirm);shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    summary=dict(status='finished',batch=args.batch,data_seed=920100000,previous_data_seed=920000000,series=512,query=65536,windows=windows.tolist(),conditions=names,
        all_model_parameters_unchanged=True,cohort_sha256=manifests[0]['cohort_sha256'],
        max_split_control_difference=max(v['max_abs_difference'] for m in manifests for v in m['split_controls']),
        max_zero_all_control_difference=max(v['max_abs_difference'] for m in manifests for v in m['zero_all_checks']),
        total_worker_seconds=sum(m['elapsed_seconds'] for m in manifests),confirmation_4k=confirm,selected_windows=[],
        uncertainty='95% percentile bootstrap intervals from 1000 paired resamples of 512 series, separately per checkpoint; not training-seed uncertainty or simultaneous intervals.',
        caveats=['The 4k comparison confirms prespecified heads and reset position on a fresh cohort; the other reset positions are exploratory.',
                 'Any best window selected here needs another cohort for independent validation.',
                 'Other recurrent heads and convolution caches retain old information during selective resets.',
                 'At 64k recovery, reset is before the first token; all conditions equal unchanged full history by construction.',
                 'Head indices need not represent identical computations across checkpoints.'])
    assert len({m['cohort_sha256'] for m in manifests})==1
    for l in LENGTHS:
        ys=np.stack([groups[l,s] for s in SEEDS]);mean=ys.mean(0)
        for head in ['L4H2','L4H4']:
            k=names.index(head);j=int(np.argmin(mean[:,k]));summary['selected_windows'].append(dict(train_context=l,head=head,window=int(windows[j]),mean_mse=float(mean[j,k]),mean_ratio_to_carry=float(mean[j,k]/mean[j,0]),seed_ratios=(ys[:,j,k]/ys[:,j,0]).tolist(),selection='Minimum two-seed mean MSE on this new cohort; exploratory, including no-op start-of-sequence reset'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def finish(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    ticks=['512','1k','2k','4k','8k','16k','32k','64k']
    fig,axes=plt.subplots(2,4,figsize=(15,8),sharex=True,sharey=True)
    for col,l in enumerate(LENGTHS):
        for row,s in enumerate(SEEDS):
            ax=axes[row,col];v=groups[l,s];ci=intervals[l,s]
            ax.axhline(1,color='black',lw=1,ls=':',label='Normal carry')
            for name,color in [('L4H4','tab:orange'),('L4H2','tab:blue')]:
                k=names.index(name);ax.plot(windows,v[:,k]/v[:,0],color=color,marker='o',ms=3,label=f'Reset {name}')
                ax.fill_between(windows,ci[0,:,k],ci[1,:,k],color=color,alpha=.13)
            ax.axvline(4096,color='gray',lw=.7,alpha=.5);ax.set_xscale('log',base=2);ax.set_yscale('log',base=2);ax.set_yticks([.25,.5,1,2,4,8],['0.25','0.5','1','2','4','8']);ax.set_xticks(windows,ticks,rotation=45);ax.grid(alpha=.15);ax.set_title(f'Train {l:,} · seed {s}')
            if col==0:ax.set_ylabel('MSE / normal-carry MSE')
            if row==1:ax.set_xlabel('Observations after reset')
            if row==0 and col==0:ax.legend(fontsize=8)
    fig.suptitle('Fresh series · targeted head resets at a fixed 64k query\nBelow 1 improves accuracy; above 1 worsens it',fontsize=14)
    fig.text(.5,.01,'Shading: 95% paired bootstrap intervals over 512 series. Gray line: prespecified 4k confirmation. At 64k, reset precedes all data.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.92]);finish(fig,'head_position_effects')
    fig,axes=plt.subplots(2,4,figsize=(15,8),sharex=True,sharey=True)
    for col,l in enumerate(LENGTHS):
        for row,s in enumerate(SEEDS):
            ax=axes[row,col];v=groups[l,s]
            for name,color,style in [('carry','black',':'),('L4H4','tab:orange','-'),('L4H2','tab:blue','-'),('fresh_window','gray','--')]:
                k=names.index(name);ax.plot(windows,v[:,k],color=color,ls=style,marker='.' if name!='carry' else None,label='Normal carry' if name=='carry' else 'Fresh-window replay' if name=='fresh_window' else f'Reset {name}')
            ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(windows,ticks,rotation=45);ax.grid(alpha=.15);ax.set_title(f'Train {l:,} · seed {s}')
            if col==0:ax.set_ylabel('MSE against true conditional mean')
            if row==1:ax.set_xlabel('Observations after reset / replayed')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,fontsize=10)
    fig.suptitle('Accuracy on fresh series · same 64k query · no retraining or gate changes',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.88]);finish(fig,'position_accuracy')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,s in zip(axes,SEEDS):
        for name,color,offset in [('L4H4','tab:orange',-.09),('L4H2','tab:blue',.09)]:
            r=[next(v for v in confirm if v['train_context']==l and v['seed']==s and v['condition']==name) for l in LENGTHS]
            x=np.arange(4)+offset;y=np.array([v['fresh_ratio'] for v in r]);lo=np.array([v['fresh_ci_low'] for v in r]);hi=np.array([v['fresh_ci_high'] for v in r])
            ax.plot(x,[v['old_ratio'] for v in r],color=color,ls=':',marker='x',alpha=.65,label=f'{name}: original cohort')
            ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],color=color,marker='o',capsize=3,label=f'{name}: fresh cohort')
        ax.axhline(1,color='black',ls='--',lw=1);ax.set_xticks(range(4),['512','1k','2k','4k']);ax.set_xlabel('Training context');ax.set_title(f'Seed {s}');ax.grid(alpha=.15);ax.legend(fontsize=8)
    axes[0].set_ylabel('MSE / normal-carry MSE');fig.suptitle('Prespecified 4k reset: original versus fresh series\nLower is better; error bars are paired 95% bootstrap intervals on fresh series',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.86]);finish(fig,'confirmation_4k')
    (out/'README.md').write_text('''# Targeted reset-position sweep on fresh series

Eight frozen GDN checkpoints: training contexts 512, 1024, 2048, 4096 and training seeds 185, 186. The new evaluation cohort has 512 independent AR(1) series, seed 920100000; the earlier cohort used 920000000. All checkpoints use identical fresh series and a fixed query at transition 65536.

Reset layer 4 head 2 or head 4 independently, leaving 512, 1024, 2048, 4096, 8192, 16384, or 32768 transitions before the query. Other states and all parameters/gate rules remain unchanged. Controls carry all state, reset all recurrent state while keeping convolution caches, or replay only the visible suffix from fresh state. At a 65536-transition recovery window the reset is before all observations, so every condition equals full-history prediction by construction.

The same two heads and the 4096 recovery window were selected before this cohort was evaluated. That comparison is the fresh-cohort confirmation. The position sweep and any best-window selection remain exploratory. This does not add independent training seeds.

- head_position_effects: error relative to matched normal carry, per training context and seed. Both axes use logarithmic scales; below one is better. Shaded intervals are paired bootstrap intervals across independent series, not across trained models.
- position_accuracy: absolute conditional-mean MSE and fresh-window replay controls. Both axes are logarithmic.
- confirmation_4k: original and new cohorts at the prespecified reset position.
- metrics.csv: every condition; confirmation_4k.csv: old/new comparison.
- raw: exact predictions, reference values, source snapshots, resolved configs and implementation checks.

Bootstrap intervals use 1000 paired resamples with seed 261126. They are pointwise percentile intervals, not simultaneous intervals or corrections for choosing the best result. Selective heads can receive old information from other retained states. No retraining or alpha/beta interventions occur in this sweep.
''')
    print(json.dumps({k:summary[k] for k in ['status','batch','total_worker_seconds','max_split_control_difference','max_zero_all_control_difference','confirmation_4k','selected_windows']},indent=2))
if __name__=='__main__':main()
