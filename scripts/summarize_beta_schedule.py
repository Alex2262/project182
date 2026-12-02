"""Compare selective beta schedules with frozen GDN and Transformer baselines."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LABEL={'original':'Original GDN','selected_inverse512':'Slow heads: 512/t','selected_inverse1024':'Slow heads: 1k/t','all_inverse512':'All heads: 512/t','selected_constant_half':'Slow heads: constant ½'}
COLOR={'original':'#222222','selected_inverse512':'#d65f14','selected_inverse1024':'#229a58','all_inverse512':'#ae4ba2','selected_constant_half':'#887239'}

def digest(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batch',required=True);args=parser.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch;raw=control/'artifacts'
    state=json.loads((raw/'manifest.json').read_text());plan=state['plan'];p=plan['comparison_protocol']
    assert state['status']=='finished' and len(state['completed'])==15
    assert state['verified_reference_hashes']==p['reference_array_sha256']
    out=ROOT/'results/2026-12-02-gdn-beta-schedules';out.mkdir(exist_ok=True)
    archive=out/'raw';archive.mkdir(exist_ok=True)
    for file in raw.iterdir():
        if file.is_file():shutil.copy2(file,archive/file.name)
    shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    with np.load(raw/'reference.npz') as z:ref={k:z[k] for k in z.files}
    for k,v in p['reference_array_sha256'].items():assert digest(ref[k])==v
    seeds=[185,186,188];hs=ref['histories'];names=list(LABEL);curves={};sources=[];prior_checks=[]
    hg=ROOT/'results/2026-11-29-gdn-history-gradient';hgplan=json.loads((hg/'resolved_plan.json').read_text())
    for seed in seeds:
        with np.load(raw/f's{seed}_predictions.npz') as z:
            pred=z['prediction'];assert list(z['conditions'])==names;np.testing.assert_array_equal(z['histories'],hs)
        assert pred.shape==(5,2048,8) and np.isfinite(pred).all()
        checks=state['checks'][f's{seed}'];assert checks['neutral_hook_exact'] and checks['parameter_sha256_before']==checks['parameter_sha256_after']
        for j,name in enumerate(names):
            curves[name,seed]=np.mean((pred[j]-ref['oracle'])**2,axis=0)
            if j and name!='all_inverse512' and not any(r['selected_heads'] for r in state['selection'][f's{seed}']):
                np.testing.assert_array_equal(pred[j],pred[0])
            if j:
                cut=2 if name=='selected_inverse1024' else 1
                np.testing.assert_array_equal(pred[j,:,:cut],pred[0,:,:cut])
            reported=next(r for r in state['completed'] if r['seed']==seed and r['condition']==name)
            np.testing.assert_allclose(curves[name,seed],[r['mse'] for r in reported['metrics']],rtol=1e-10)
        parent=next(c for c in hgplan['configs'] if c['training']['seed']==seed and c['arm']=='full')
        directory=hg/'raw'/parent['run_name']
        with np.load(directory/'test_reference.npz') as z:
            for k,v in p['reference_array_sha256'].items():assert digest(z[k])==v
        with np.load(directory/'test_step_0.npz') as z:prior=z['prediction']
        prior_checks.append(dict(seed=seed,source=str(directory.relative_to(ROOT)),prediction_rms_difference=float(np.sqrt(np.mean((prior-pred[0])**2))),max_abs_difference=float(np.max(np.abs(prior-pred[0]))),old_mse_64k=float(np.mean((prior[:,-1]-ref['oracle'][:,-1])**2)),new_mse_64k=float(curves['original',seed][-1])))
    tf=[];old=ROOT/'results/2026-11-30-fixed-cohort-comparison';op=json.loads((old/'resolved_plan.json').read_text())
    for c in op['configs']:
        if c['model']['family']!='transformer_nope':continue
        directory=old/'raw'/c['run_name']
        with np.load(directory/'test_reference.npz') as z:
            for k,v in p['reference_array_sha256'].items():assert digest(z[k])==v
        with np.load(directory/'test_predictions.npz') as z:pred=z['prediction']
        tf.append(np.mean((pred-ref['oracle'])**2,axis=0));sources.append(dict(seed=c['training']['seed'],path=str(directory.relative_to(ROOT))))
    assert len(tf)==3;tf=np.stack(tf);bayes=np.mean((ref['bayes']-ref['oracle'])**2,axis=0)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def panel(ax,ss,omit=()):
        for name in names:
            if name in omit:continue
            ys=np.stack([curves[name,s] for s in ss]);ax.plot(hs,ys.mean(0),'-o',color=COLOR[name],label=LABEL[name],ms=4)
            if len(ss)>1:ax.fill_between(hs,ys.min(0),ys.max(0),color=COLOR[name],alpha=.09)
        ax.plot(hs,tf.mean(0),'--',color='#2673b8',lw=2,label='Transformer trained 512 (3-seed mean)')
        ax.plot(hs,bayes,':',color='#777777',lw=2,label='Bayes: full history')
        ax.set(xscale='log',yscale='log',xlabel='Observed history',ylabel='MSE against oracle conditional mean')
        ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k']);ax.grid(alpha=.18)
    foot=('4×256 GDN trained on 512; frozen weights. Same 2,048 series, seed 93090003; full-history inference.\n'
          'GDN seeds 185/186/188; Transformer seeds 185/186/187. Schedules start after their turn-on position.')
    fig,ax=plt.subplots(figsize=(12,8));panel(ax,seeds);ax.legend(fontsize=10)
    ax.set_title('Selective slowing of GDN updates at inference\nMeans over three seeds; shading spans GDN seeds',pad=14)
    fig.text(.5,.015,foot,ha='center',fontsize=10);fig.tight_layout(rect=(0,.09,1,1))
    for ext in ['png','pdf']:fig.savefig(out/f'comparison_mean.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(19,6.6),sharey=True)
    for ax,s in zip(axes,seeds):
        panel(ax,[s])
        count=sum(len(r['selected_heads']) for r in state['selection'][f's{s}'])
        ax.set_title(f'GDN seed {s} · {count} selected heads')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.92),fontsize=10)
    fig.suptitle('Beta schedules by seed · same Transformer mean repeated as a reference',fontsize=16)
    fig.text(.5,.015,foot,ha='center',fontsize=10);fig.tight_layout(rect=(0,.10,1,.78))
    for ext in ['png','pdf']:fig.savefig(out/f'comparison_by_seed.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(19,6.6),sharey=True)
    for ax,s in zip(axes,seeds):
        panel(ax,[s],omit=('all_inverse512',))
        count=sum(len(r['selected_heads']) for r in state['selection'][f's{s}'])
        ax.set_title(f'GDN seed {s} · {count} selected heads')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.92),fontsize=10)
    fig.suptitle('Selected-head schedules by seed · all-head intervention omitted for detail',fontsize=16)
    fig.text(.5,.015,foot,ha='center',fontsize=10);fig.tight_layout(rect=(0,.10,1,.78))
    for ext in ['png','pdf']:fig.savefig(out/f'selected_by_seed.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(17,5.5),sharey=True);selection={}
    for ax,s in zip(axes,seeds):
        rows=state['selection'][f's{s}'];lifes=np.array([r['median_half_life_lower_bound'] for r in rows]).reshape(-1)
        selected=np.array([h in r['selected_heads'] for r in rows for h in range(4)])
        selection[str(s)]=[f"L{r['layer']}H{h}" for r in rows for h in r['selected_heads']]
        ax.bar(np.arange(16),lifes,color=np.where(selected,'#229a58','#aaaaaa'));ax.axhline(1024,ls='--',color='#222222')
        ax.set_yscale('log');ax.set_xticks(range(16),[f'{l}.{h}' for l in range(4) for h in range(4)],rotation=90)
        ax.set(title=f'Seed {s}: {selected.sum()} selected',xlabel='Layer.head');ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Median α-only fading half-life (steps)')
    fig.suptitle('Head selection uses calibration traces, not forecasting errors')
    fig.text(.5,.01,'32 separate calibration series; writes at 1k/2k/3k. Unobserved half-lives are lower bounds. Green: >1,024 steps.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.94))
    for ext in ['png','pdf']:fig.savefig(out/f'head_selection.{ext}',dpi=180)
    plt.close(fig)
    means={name:np.mean([curves[name,s] for s in seeds],axis=0).tolist() for name in names}
    effects={name:{str(s):float(1-curves[name,s][-1]/curves['original',s][-1]) for s in seeds} for name in names}
    summary=dict(histories=hs.tolist(),mean_mse=means,relative_64k_improvement_by_seed=effects,selected_heads=selection,transformer_mean_mse=tf.mean(0).tolist(),bayes_mse=bayes.tolist(),baseline_reproduction=prior_checks,transformer_sources=sources,worker_seconds=state['elapsed_seconds'],selection_protocol=plan['calibration'],limitations=['Repeatedly inspected validation cohort; not fresh confirmation.','Three trained GDN seeds; shading is seed range, not a confidence interval.','Half-life criterion is a preregistered operational replication, not verified teammate implementation.','Interventions preserve model parameters and alpha rule, but downstream activations can change.','Baseline predictions can differ slightly from historical evaluations because of batching, chunk boundaries, and hardware.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    rows=[dict(condition=name,seed=s,history=int(h),mse=float(curves[name,s][i])) for name in names for s in seeds for i,h in enumerate(hs)]
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'README.md').write_text('# Selective beta schedules\n\nFive inference conditions on existing fixed-512, 4×256 GDN checkpoints, seeds 185/186/188. No training. Each seed selects heads solely from 32 separately generated calibration series (seed 93091003), using median alpha-only norm half-life greater than 1,024 steps. We trace writes at 1,024/2,048/3,072 through 8,192 and treat uncrossed half-lives as lower bounds. Selection is frozen before forecast evaluation.\n\nConditions are original; selected heads with min(1,512/t); selected heads with min(1,1024/t); all heads with min(1,512/t); and selected heads with a fixed half multiplier after 512. Multipliers act on sigmoid(beta logits), affecting both correction of old memory and addition of new writes. Positions count globally within the series across evaluation chunks; they reset only for a fresh series batch. Alpha parameters and all model weights are unchanged.\n\nAll forecasts use the canonical 2,048-series validation cohort, seed 93090003, at identical nested prefixes through 64k. Reference-array hashes and full input-stream hash are verified. Neutral hooks reproduce untouched predictions exactly; all modified conditions match original predictions before their turn-on point. Model parameter hashes remain unchanged. Prior baseline reproduction differences are reported in summary.json.\n\nThe Transformer reference reuses canonical predictions from seeds 185/186/187. This differs from the GDN seed set and is shown explicitly in the per-seed figure as the same three-seed reference mean. Shading spans model seeds; it is not a confidence interval.\n\nOne personal A100 80GB worker, 30-minute cap, no retries. Raw predictions, selection traces, source snapshots, plan and checks are released under raw/. Regenerate with `python scripts/summarize_beta_schedule.py --batch '+args.batch+'`.\n')
    print(json.dumps(dict(mean_64k={k:v[-1] for k,v in means.items()},effects=effects,selected_heads=selection,baseline_reproduction=prior_checks),indent=2))

if __name__=='__main__':main()
