"""Compare equal-position AR(1) context sweeps with the matched two-seed 512 baseline."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=(185,186)
HISTORIES=np.array([512,1024,2048,4096,8192,16384,32768,65536])
COLORS={512:'black',1024:'tab:blue',2048:'tab:orange',4096:'tab:green'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch
    plan=json.loads((control/'resolved_plan.json').read_text())
    baseline=ROOT/'results/2026-11-25-fixed512-baseline-three-seeds'
    out=ROOT/'results/2026-11-25-ar-context-sweep';out.mkdir(exist_ok=True)
    groups={};rows=[];refs={};quick={};sources=[];hashes={};finished=[];missing=[]
    baseline_summary=json.loads((baseline/'summary.json').read_text())
    for source in baseline_summary['sources']:
        path=baseline/'raw'/source['run'];m=json.loads((path/'manifest.json').read_text());c=m['config'];seed=c['training']['seed']
        if seed not in SEEDS:continue
        with np.load(path/'reference.npz') as z:
            for j,h in enumerate(z['lengths']):
                value=(z['theta'],z['latent_mean'][:,j],z['bayes_mean'][:,j],z['window_bayes_mean'][:,j])
                if int(h) in refs:
                    for a,b in zip(refs[int(h)],value):np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
                refs[int(h)]=value
        if (path/'quick_validation.json').exists() and c.get('kind')!='evaluation_only':
            quick[c['model']['family'],512,seed]=json.loads((path/'quick_validation.json').read_text())
        sources.append(dict(kind='baseline',run=source['run'],path=str(path.relative_to(ROOT))))
    with (baseline/'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            seed=int(r['seed'])
            if seed not in SEEDS:continue
            row=dict(family=r['family'],train_context=512,seed=seed,history=int(r['history']),policy=r['policy'],mse=float(r['mse']))
            rows.append(row)
            groups.setdefault((r['family'],512,seed),{})[int(r['history']),r['policy']]=float(r['mse'])
    for c in plan['configs']:
        base=control/'artifacts'/c['run_name'];family=c['model']['family'];t=c['training'];seed=t['seed'];length=t['lengths'][0]
        if not (base/'manifest.json').exists():missing.append(c['run_name']);continue
        m=json.loads((base/'manifest.json').read_text())
        if (base/'quick_validation.json').exists():quick[family,length,seed]=json.loads((base/'quick_validation.json').read_text())
        metric_file=base/'metrics_step_2500.json';prediction_file=base/'predictions_step_2500.npz'
        if not metric_file.exists() or json.loads(metric_file.read_text())['status']!='finished':missing.append(c['run_name']);continue
        assert m['completed_steps']==2500 and m['training_positions']==327680000
        assert m['series_consumed']==t['series_per_run']==327680000//length
        assert t['tokens_per_step']==131072 and t['batch_size']*length==131072
        with np.load(base/'reference.npz') as z:
            reference={k:z[k] for k in z.files}
        with np.load(prediction_file) as z:
            pred=z['prediction'];origins=z['origins'];np.testing.assert_array_equal(z['policies'],['full','window512'])
        np.testing.assert_array_equal(origins,HISTORIES)
        assert pred.shape==(512,8,2) and np.isfinite(pred).all()
        np.testing.assert_array_equal(pred[:,0,0],pred[:,0,1])
        for j,h in enumerate(origins):
            value=(reference['theta'],reference['latent_mean'][:,j],reference['bayes_mean'][:,j],reference['window_bayes_mean'][:,j])
            for a,b in zip(refs[int(h)],value):np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
        errors=(pred-reference['latent_mean'][:,:,None])**2
        key=(family,length,seed);groups[key]={}
        for j,h in enumerate(origins):
            for k,policy in enumerate(('full','window512')):
                value=float(errors[:,j,k].mean());groups[key][int(h),policy]=value
                rows.append(dict(family=family,train_context=length,seed=seed,history=int(h),policy=policy,mse=value))
        hashes.setdefault((length,seed),set()).add(m['training_data_sha256'])
        finished.append(c['run_name']);sources.append(dict(kind='new',run=c['run_name'],path=str(base.relative_to(ROOT)),status=m['status']))
        dst=out/'raw'/c['run_name'];dst.mkdir(parents=True,exist_ok=True)
        for p in base.iterdir():
            if p.suffix in ('.json','.npz','.py'):shutil.copy2(p,dst/p.name)
    assert all(len(v)==1 for v in hashes.values()),'Architectures received different training streams'
    if not args.partial:assert not missing,missing
    summary=dict(status='partial' if missing else 'final_predictions_complete',seeds=list(SEEDS),training_positions_per_run=327680000,
        steps_per_run=2500,positions_per_step=131072,validation_series=512,finished_final_predictions=finished,pending_final_predictions=missing,
        paired_training_data=True,sources=sources,results=[],limitations=['Two seeds; repeatedly inspected validation cohort.',
        'At equal total positions and optimizer steps, longer contexts use fewer independent series per batch and per run.',
        '512-trained Transformer baseline has only been evaluated through 16k; its curve is not extrapolated.',
        'Same data budget is not the same compute budget.'])
    for family in ('transformer_nope','gated_deltanet'):
        for length in (512,1024,2048,4096):
            if not all((family,length,seed) in groups for seed in SEEDS):continue
            for h in HISTORIES:
                if not all((int(h),'full') in groups[family,length,seed] for seed in SEEDS):continue
                for policy in ('full','window512'):
                    y=[groups[family,length,s][int(h),policy] for s in SEEDS]
                    summary['results'].append(dict(family=family,train_context=length,history=int(h),policy=policy,mean=float(np.mean(y)),seed_values=y))
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    for mode in ('full_history','full_vs_reset'):
        fig,axes=plt.subplots(1,2,figsize=(12.5,5.7),sharey=True)
        for ax,family,title in zip(axes,('transformer_nope','gated_deltanet'),('Transformer','Gated DeltaNet')):
            for length in (512,1024,2048,4096):
                rs=[r for r in summary['results'] if r['family']==family and r['train_context']==length and r['policy']=='full']
                if not rs:continue
                x=np.array([r['history'] for r in rs]);y=np.array([r['seed_values'] for r in rs])
                label=f'Train {length//1024 if length>512 else 512}{"k" if length>512 else ""}'
                ax.plot(x,y.mean(1),color=COLORS[length],marker='o',label=label)
                ax.fill_between(x,y.min(1),y.max(1),color=COLORS[length],alpha=.10)
                if mode=='full_vs_reset':
                    window=[np.mean([groups[family,length,s][int(h),'window512'] for s in SEEDS]) for h in x]
                    ax.plot(x,window,color=COLORS[length],ls='--',alpha=.85)
            bayes=[np.mean((refs[int(h)][2]-refs[int(h)][1])**2) for h in HISTORIES]
            ax.plot(HISTORIES,bayes,color='gray',lw=1.7,label='Bayes: full')
            if mode=='full_vs_reset':
                ax.plot(HISTORIES,[np.mean((refs[int(h)][3]-refs[int(h)][1])**2) for h in HISTORIES],color='gray',ls='--',label='Bayes: latest 512')
            ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(HISTORIES,['512','1k','2k','4k','8k','16k','32k','64k'])
            ax.set_xlabel('Observed history at evaluation');ax.set_title(title);ax.grid(alpha=.2);ax.legend(fontsize=9)
        axes[0].set_ylabel('MSE against true conditional mean')
        fig.suptitle('AR(1) · 4×256 · 327.68M training positions · 2,500 steps · peak LR 1e-4'+(' · PARTIAL' if missing else ''),fontsize=13)
        caption='Means and ranges of seeds 185/186; same 512 validation series. 512-trained Transformer stops at 16k.'
        if mode=='full_vs_reset':caption+='\nSolid: full history. Dashed: latest-512 replay from a fresh state.'
        else:caption+='\nAll predictions use full history. Sequence batches decrease from 256 to 32 as training context grows.'
        fig.text(.5,.015,caption,ha='center',fontsize=9);fig.tight_layout(rect=[0,.075,1,.94])
        for ext in ('png','pdf'):fig.savefig(out/f'{mode}.{ext}',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.2),sharey=True)
    for ax,family,title in zip(axes,('transformer_nope','gated_deltanet'),('Transformer','Gated DeltaNet')):
        for length in (512,1024,2048,4096):
            for seed,style in [(185,'-'),(186,'--')]:
                q=quick.get((family,length,seed),[])
                if not q:continue
                ax.plot([r['step']*131072/1e6 for r in q],[r['conditional_mean_mse'] for r in q],color=COLORS[length],ls=style,label=f'Train {length}' if seed==185 else None)
        ax.axhline(np.mean((refs[512][2]-refs[512][1])**2),color='gray',label='Bayes: 512')
        ax.set_yscale('log');ax.set_xlabel('Training positions (millions)');ax.set_title(title);ax.grid(alpha=.2);ax.legend(fontsize=9)
    axes[0].set_ylabel('512-history validation MSE');fig.suptitle('Same short-history validation; solid seed 185, dashed seed 186',fontsize=12)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'learning_curves.{ext}',dpi=180)
    plt.close(fig)
    print(json.dumps({'finished':len(finished),'pending':len(missing),'results':[r for r in summary['results'] if r['history'] in (512,16384,65536) and r['policy']=='full']},indent=2))

if __name__=='__main__':main()
