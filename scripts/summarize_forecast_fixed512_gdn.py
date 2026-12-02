"""Summarize the fixed-512 GDN sweep from released per-series predictions."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/'outputs/forecast_reference_train_control/alex_261125_tf512_batchlr_163535'
OUT=ROOT/'results/2026-11-25-transformer-fixed512'

def main():
    global CONTROL, OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',default=CONTROL.name)
    parser.add_argument('--output',default=str(OUT.relative_to(ROOT)))
    args=parser.parse_args()
    CONTROL=ROOT/'outputs/forecast_reference_train_control'/args.batch
    OUT=ROOT/args.output
    plan=json.loads((CONTROL/'resolved_plan.json').read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    records=[];curves=[];manifests=[];references=[]
    for index,c in enumerate(plan['configs'],1):
        t=c['training'];base=CONTROL/'artifacts'/c['run_name']
        manifest=json.loads((base/'manifest.json').read_text())
        assert manifest['status']=='finished', (index,manifest['status'])
        assert manifest['completed_steps']==t['steps']
        assert manifest['training_positions']==327680000 and manifest['series_consumed']==640000
        manifests.append(manifest)
        with np.load(base/'reference.npz',allow_pickle=False) as z: ref={k:z[k] for k in z.files}
        if references:
            for k in ['lengths','latent_mean','bayes_mean','theta']:
                np.testing.assert_array_equal(ref[k],references[0][k])
        references.append(ref)
        for step in t['checkpoint_steps']:
            with np.load(base/f'predictions_step_{step}.npz',allow_pickle=False) as z:
                pred=z['prediction'];origins=z['origins'];policies=z['policies']
            assert pred.shape==(512,6,2) and np.isfinite(pred).all()
            np.testing.assert_array_equal(policies,['full','window512'])
            np.testing.assert_array_equal(pred[:,0,0],pred[:,0,1])
            mse=((pred-ref['latent_mean'][:,:,None])**2).mean(0)
            if step==t['steps']:curves.append((index,c,origins,mse))
            for j,origin in enumerate(origins):
                for k,policy in enumerate(policies):
                    errors=(pred[:,j,k]-ref['latent_mean'][:,j])**2
                    bayes=ref['bayes_mean'][:,j] if k==0 else ref['window_bayes_mean'][:,j]
                    records.append(dict(run=index,batch=t['batch_size'],peak_lr=t['learning_rate'],seed=t['seed'],step=step,
                        positions=step*t['tokens_per_step'],origin=int(origin),policy=str(policy),
                        mse=float(errors.mean()),series_se=float(errors.std(ddof=1)/np.sqrt(len(errors))),
                        disagreement_with_policy_bayes=float(((pred[:,j,k]-bayes)**2).mean()),
                        final=step==t['steps']))
        target=OUT/'raw'/c['run_name'];target.mkdir(parents=True,exist_ok=True)
        for file in base.iterdir():
            if file.suffix in ('.json','.npz','.py'):shutil.copy2(file,target/file.name)
    data_hashes={}
    for m in manifests:
        seed=m['config']['training']['seed']
        data_hashes.setdefault(seed,set()).add(m['training_data_sha256'])
    assert all(len(h)==1 for h in data_hashes.values())
    assert len({next(iter(h)) for h in data_hashes.values()})==len(data_hashes)
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    finals=[r for r in records if r['final'] and r['policy']=='full']
    ranking=sorted([r for r in finals if r['origin']==512],key=lambda r:r['mse'])
    longrank=sorted([r for r in finals if r['origin']==16384],key=lambda r:r['mse'])
    ref=references[0];x=ref['lengths'];bayes=((ref['bayes_mean']-ref['latent_mean'])**2).mean(0)
    window_bayes=((ref['window_bayes_mean']-ref['latent_mean'])**2).mean(0)
    summary={'status':'all_finished','training_positions_per_run':327680000,'series_per_run':640000,
        'training_data_sha256_by_seed':{str(seed):next(iter(h)) for seed,h in data_hashes.items()},
        'ranking_512':ranking,'ranking_16384':longrank,'bayes':dict(zip(map(str,x),map(float,bayes))),
        'training_seeds':sorted(data_hashes),'validation_series':512,'confirmation_set_opened':False,
        'training_seconds':[m['training_elapsed_seconds'] for m in manifests],
        'total_worker_seconds':sum(m['elapsed_seconds'] for m in manifests)}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shutil.copy2(CONTROL/'resolved_plan.json',OUT/'resolved_plan.json')
    rates=sorted({c['training']['learning_rate'] for c in plan['configs']})
    aggregate=[]
    for lr in rates:
        pair=[v[3] for v in curves if v[1]['training']['learning_rate']==lr]
        assert len(pair)==2
        mean=np.mean(pair,axis=0)
        aggregate.append(dict(peak_lr=lr,full_512=float(mean[0,0]),full_16384=float(mean[-1,0]),window_16384=float(mean[-1,1])))
    summary['lr_means']=sorted(aggregate,key=lambda r:r['full_512'])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    transformer=ROOT/'results/2026-11-25-transformer-fixed512-refine/raw/alex_261125_tf512_refine_165100_r05_b256_lr0.0001_s185'
    with np.load(transformer/'reference.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['latent_mean'],ref['latent_mean'])
    with np.load(transformer/'predictions_step_2500.npz',allow_pickle=False) as z:
        tf_mse=((z['prediction']-ref['latent_mean'][:,:,None])**2).mean(0)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for policy,ax in enumerate(axes):
        for lr in rates:
            pair=np.stack([v[3][:,policy] for v in curves if v[1]['training']['learning_rate']==lr])
            line,=ax.plot(x,pair.mean(0),marker='o',label=f'GDN LR {lr:g}')
            ax.fill_between(x,pair.min(0),pair.max(0),color=line.get_color(),alpha=.10)
        ax.plot(x,tf_mse[:,policy],color='black',lw=2,label='Transformer LR 0.0001 (s185)')
        ax.plot(x,bayes if policy==0 else window_bayes,color='gray',ls='--',label='Bayes')
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(x,['512','1k','2k','4k','8k','16k'])
        ax.set_title(['Full history','Latest 512 replay'][policy]);ax.set_xlabel('Evaluation history');ax.grid(alpha=.2)
    axes[0].set_ylabel('MSE against oracle conditional mean');axes[0].legend(fontsize=8)
    fig.suptitle('4×256 · fixed 512 training · batch 256 · 327.68M positions per run')
    fig.text(.5,.015,'GDN means and ranges over two seeds; Transformer one seed; same 512 validation series.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.05,1,.94])
    for suffix in ('png','pdf'):fig.savefig(OUT/f'history_grid.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for seed,ax in zip((185,186),axes):
        for c in plan['configs']:
            tr=c['training']
            if tr['seed']!=seed:continue
            quick=json.loads((CONTROL/'artifacts'/c['run_name']/'quick_validation.json').read_text())
            ax.plot([r['step']*tr['tokens_per_step']/1e6 for r in quick],[r['conditional_mean_mse'] for r in quick],label=f"LR {tr['learning_rate']:g}")
        ax.axhline(bayes[0],color='gray',ls='--',label='Bayes: 512');ax.set_yscale('log');ax.grid(alpha=.2)
        ax.set_xticks([0,100,200,300]);ax.set_title(f'Seed {seed}');ax.set_xlabel('Training positions consumed (millions)');ax.legend(fontsize=9)
    axes[0].set_ylabel('512-history validation MSE')
    fig.suptitle('GDN learning curves · fixed 512 training · batch 256');fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(OUT/f'validation_curves.{suffix}',dpi=180)
    plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if not k.startswith('ranking')},indent=2))

if __name__=='__main__':main()
