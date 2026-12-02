"""Validate and summarize the two-seed nonlinear baseline comparison."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batch',required=True);parser.add_argument('--recovery-batch');a=parser.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/a.batch
    plan=json.loads((control/'resolved_plan.json').read_text());out=ROOT/'results/2026-11-25-nonlinear-fixed512';out.mkdir(exist_ok=True)
    replacements={};recovery_control=None
    if a.recovery_batch:
        recovery_control=ROOT/'outputs/forecast_reference_train_control'/a.recovery_batch
        recovery_plan=json.loads((recovery_control/'resolved_plan.json').read_text())
        replacements={c['original_run_name']:c for c in recovery_plan['configs']}
    refs={};groups={};quick={};rows=[];hashes={};manifests=[];provenance=[];interrupted_seconds=0
    for c in plan['configs']:
        original_name=c['run_name'];source_control=control
        if original_name in replacements:
            old=json.loads((control/'artifacts'/original_name/'manifest.json').read_text())
            interrupted_seconds+=old.get('elapsed_seconds',0)
            c=replacements[original_name];source_control=recovery_control
        provenance.append(dict(original_run=original_name,completed_run=c['run_name']))
        d=c['data']['dimension'];family=c['model']['family'];seed=c['training']['seed'];key=(d,family,seed)
        base=source_control/'artifacts'/c['run_name'];m=json.loads((base/'manifest.json').read_text())
        assert m['status']=='finished' and m['completed_steps']==2500 and m['training_positions']==327680000 and m['series_consumed']==640000
        manifests.append(m);hashes.setdefault((d,seed),set()).add(m['training_data_sha256'])
        with np.load(base/'reference.npz',allow_pickle=False) as z:ref={k:z[k] for k in z.files}
        if d in refs:
            for name in ('weights','latent_mean','bayes_mean','posterior_risk'):np.testing.assert_array_equal(ref[name],refs[d][name])
        refs[d]=ref
        for step in (625,1250,1875,2500):
            with np.load(base/f'predictions_step_{step}.npz',allow_pickle=False) as z:
                p=z['prediction'];x=z['origins'];np.testing.assert_array_equal(z['policies'],['full','window512'])
            assert p.shape==(512,6,2) and np.isfinite(p).all();np.testing.assert_array_equal(p[:,0,0],p[:,0,1])
            err=(p-ref['latent_mean'][:,:,None])**2
            if step==2500:groups[key]=err.mean(0)
            for j,h in enumerate(x):
                for k,policy in enumerate(('full','window512')):
                    rows.append(dict(dimension=d,family=family,seed=seed,step=step,history=int(h),policy=policy,mse=float(err[:,j,k].mean()),series_se=float(err[:,j,k].std(ddof=1)/np.sqrt(len(p))),disagreement_with_full_bayes=float(((p[:,j,k]-ref['bayes_mean'][:,j])**2).mean())))
        quick[key]=json.loads((base/'quick_validation.json').read_text())
        dst=out/'raw'/c['run_name'];dst.mkdir(parents=True,exist_ok=True)
        for f in base.iterdir():
            if f.suffix in ('.json','.npz','.py'):shutil.copy2(f,dst/f.name)
    paired=all(len(v)==1 for v in hashes.values())
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(status='all_finished',seeds=[185,186],positions_per_run=327680000,series=512,paired_training_streams=paired,training_data_hashes={f'd{d}_s{s}':sorted(v) for (d,s),v in hashes.items()},total_recorded_worker_seconds=sum(m['elapsed_seconds'] for m in manifests)+interrupted_seconds,recovery_mapping=provenance,results=[])
    for d in (8,32):
        bayes=((refs[d]['bayes_mean']-refs[d]['latent_mean'])**2).mean(0)
        for family in ('transformer_nope','gated_deltanet'):
            p=np.stack([groups[d,family,s] for s in (185,186)])
            for j,h in enumerate(x):
                summary['results'].append(dict(dimension=d,family=family,history=int(h),full_mean=float(p[:,j,0].mean()),window_mean=float(p[:,j,1].mean()),full_seeds=p[:,j,0].tolist(),window_seeds=p[:,j,1].tolist(),bayes=float(bayes[j])))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    if recovery_control:shutil.copy2(recovery_control/'resolved_plan.json',out/'recovery_plan.json')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,5.2))
    for d,ax in zip((8,32),axes):
        for family,label,color in [('transformer_nope','Transformer','tab:blue'),('gated_deltanet','GDN','tab:orange')]:
            p=np.stack([groups[d,family,s] for s in (185,186)])
            for k,style,policy in [(0,'-','full'),(1,'--','latest 512')]:
                ax.plot(x,p[:,:,k].mean(0),color=color,ls=style,marker='o',label=f'{label}: {policy}')
                if k==0:ax.fill_between(x,p[:,:,k].min(0),p[:,:,k].max(0),color=color,alpha=.12)
        ax.plot(x,((refs[d]['bayes_mean']-refs[d]['latent_mean'])**2).mean(0),color='gray',label='Bayes: full')
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(x,['512','1k','2k','4k','8k','16k']);ax.grid(alpha=.2)
        ax.set_title(f'{d} nonlinear features');ax.set_xlabel('Evaluation history');ax.legend(fontsize=8)
    axes[0].set_ylabel('MSE against true conditional mean')
    fig.suptitle('Fixed baseline · 4×256 · context 512 · batch 256 · peak LR 1e-4')
    fig.text(.5,.015,'Means and full-history ranges of two seeds; same 512 series per task. Panel y-axis scales differ.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.94])
    for ext in ('png','pdf'):fig.savefig(out/f'history.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for d,ax in zip((8,32),axes):
        for family,label,color in [('transformer_nope','Transformer','tab:blue'),('gated_deltanet','GDN','tab:orange')]:
            for seed,style in [(185,'-'),(186,'--')]:
                q=quick[d,family,seed];ax.plot([r['step']*131072/1e6 for r in q],[r['conditional_mean_mse'] for r in q],color=color,ls=style,label=f'{label} s{seed}')
        ax.axhline(((refs[d]['bayes_mean'][:,0]-refs[d]['latent_mean'][:,0])**2).mean(),color='gray',label='Bayes: 512')
        ax.set_yscale('log');ax.set_xticks([0,100,200,300]);ax.set_xlabel('Training positions (millions)');ax.set_title(f'{d} nonlinear features');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('512-context validation MSE');fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'validation_curves.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for d,ax in zip((8,32),axes):
        for seed,color in [(185,'tab:orange'),(186,'tab:purple')]:
            p=groups[d,'gated_deltanet',seed]
            for k,style,policy in [(0,'-','full'),(1,'--','latest 512')]:
                ax.plot(x,p[:,k],color=color,ls=style,marker='o',label=f'GDN seed {seed}: {policy}')
        transformer=np.stack([groups[d,'transformer_nope',s] for s in (185,186)]).mean(0)
        ax.plot(x,transformer[:,0],color='tab:blue',label='Transformer mean: full')
        ax.plot(x,((refs[d]['bayes_mean']-refs[d]['latent_mean'])**2).mean(0),color='gray',label='Bayes: full')
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(x,['512','1k','2k','4k','8k','16k']);ax.grid(alpha=.2)
        ax.set_title(f'{d} nonlinear features');ax.set_xlabel('Evaluation history');ax.legend(fontsize=8)
    axes[0].set_ylabel('MSE against true conditional mean');fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'gdn_seeds.{ext}',dpi=180)
    plt.close(fig)
    print(json.dumps({**summary,'results':[r for r in summary['results'] if r['history'] in (512,16384)]},indent=2))

if __name__=='__main__':main()
