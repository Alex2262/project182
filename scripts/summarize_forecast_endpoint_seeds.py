"""Five-seed GDN endpoint replication with the established fixed training recipe."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188,189,190]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.loads((control/'resolved_plan.json').read_text())
    old=ROOT/'results/2026-11-25-ar-context-sweep';out=ROOT/'results/2026-11-26-gdn-endpoint-five-seeds';out.mkdir(exist_ok=True)
    rows=[];curves={};refs={};sources=[]
    for row in csv.DictReader((old/'metrics.csv').open()):
        if row['family']=='gated_deltanet' and int(row['train_context']) in (512,4096):
            rows.append({k:(int(v) if k in ('train_context','seed','history') else float(v) if k=='mse' else v) for k,v in row.items()})
    for source in json.loads((old/'summary.json').read_text())['sources']:
        base=ROOT/source['path'];m=json.loads((base/'manifest.json').read_text());c=m['config'];l=c['training']['lengths'][0];s=c['training']['seed']
        if c['model']['family']!='gated_deltanet' or l not in (512,4096):continue
        if c.get('kind')!='evaluation_only' and (base/'training.json').exists():
            curves[l,s]=(json.loads((base/'training.json').read_text()),json.loads((base/'quick_validation.json').read_text()))
        sources.append(source)
    for c in plan['configs']:
        base=control/'artifacts'/c['run_name'];m=json.loads((base/'manifest.json').read_text());assert m['status']=='finished',c['run_name']
        assert m['completed_steps']==2500 and m['training_positions']==327680000
        tr=c['training'];l=tr['lengths'][0];s=tr['seed'];assert tr['learning_rate']==1e-4
        with np.load(base/'predictions_step_2500.npz') as z:pred=z['prediction'];hs=z['origins']
        with np.load(base/'reference.npz') as z:r={k:z[k] for k in z.files}
        error=(pred-r['latent_mean'][:,:,None])**2
        assert np.isfinite(error).all()
        for j,h in enumerate(hs):
            for k,policy in enumerate(['full','window512']):rows.append(dict(family='gated_deltanet',train_context=l,seed=s,history=int(h),policy=policy,mse=float(error[:,j,k].mean())))
            value=(float(((r['bayes_mean'][:,j]-r['latent_mean'][:,j])**2).mean()),float(((r['window_bayes_mean'][:,j]-r['latent_mean'][:,j])**2).mean()))
            if int(h) in refs:np.testing.assert_allclose(refs[int(h)],value,rtol=0,atol=1e-12)
            refs[int(h)]=value
        curves[l,s]=(json.loads((base/'training.json').read_text()),json.loads((base/'quick_validation.json').read_text()))
        dst=out/'raw'/c['run_name'];dst.mkdir(parents=True,exist_ok=True)
        for f in base.iterdir():shutil.copy2(f,dst/f.name)
        sources.append(dict(run=c['run_name'],path=str(base.relative_to(ROOT))))
    table={(r['train_context'],r['seed'],r['history'],r['policy']):r['mse'] for r in rows}
    hs=np.array(sorted(refs));labels=['512','1k','2k','4k','8k','16k','32k','64k'];x=np.arange(8)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(13,5.2),sharey=True);stats=[]
    for ax,l,color in zip(axs,[512,4096],['tab:orange','tab:green']):
        full=np.array([[table[l,s,int(h),'full'] for h in hs] for s in SEEDS]);window=np.array([[table[l,s,int(h),'window512'] for h in hs] for s in SEEDS])
        for i,s in enumerate(SEEDS):ax.plot(x,full[i],color=color,alpha=.35,lw=1)
        ax.plot(x,full.mean(0),'o-',color=color,lw=2.5,label='GDN full history, five-seed mean');ax.fill_between(x,full.min(0),full.max(0),color=color,alpha=.12)
        ax.plot(x,window.mean(0),'o--',color=color,label='GDN latest 512, five-seed mean')
        ax.plot(x,[refs[int(h)][0] for h in hs],'k:',label='Bayes full history');ax.plot(x,[refs[int(h)][1] for h in hs],':',color='gray',label='Bayes latest 512')
        ax.set_yscale('log');ax.set_xticks(x,labels,rotation=45);ax.set_xlabel('Observed history');ax.set_title(f'Trained on {l:,} transitions');ax.grid(alpha=.2)
        stats.append(dict(train_context=l,full_512_mean=float(full[:,0].mean()),full_64k_mean=float(full[:,-1].mean()),window_64k_mean=float(window[:,-1].mean()),full_64k_by_seed=dict(zip(map(str,SEEDS),full[:,-1].tolist()))))
    axs[0].set_ylabel('MSE against oracle conditional mean');axs[0].legend(fontsize=9)
    fig.suptitle('GDN endpoint replication · fixed recipe · five seeds per training context',fontsize=15)
    fig.text(.5,.015,'Thin lines and shading show individual seeds and their range. Same 512 validation series; 327.68M training positions and 2,500 steps per model.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.94))
    for ext in ['png','pdf']:fig.savefig(out/f'endpoint_history.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    for l,color in [(512,'tab:orange'),(4096,'tab:green')]:
        for s in SEEDS:
            train,val=curves[l,s]
            axs[0].plot([r['positions']/1e6 for r in train],[r['loss'] for r in train],color=color,alpha=.3,lw=1)
            axs[1].plot([r['step']*131072/1e6 for r in val],[r['conditional_mean_mse'] for r in val],color=color,alpha=.45,lw=1)
        for ax in axs:ax.plot([],[],color=color,label=f'Train {l:,} (5 seeds)')
    axs[0].axhline(.25,color='black',ls=':',label='Innovation variance');axs[0].set_ylabel('Noisy-target training MSE');axs[1].set_ylabel('512-history validation MSE vs oracle');axs[1].set_yscale('log')
    for ax in axs:ax.set_xlabel('Training positions (millions)');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Fixed training recipe · peak LR 1e−4 · warmup and cosine decay');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'learning_curves.{ext}',dpi=180)
    plt.close(fig)
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,['family','train_context','seed','history','policy','mse']);w.writeheader();w.writerows(rows)
    summary=dict(status='finished',batch=a.batch,seeds=SEEDS,stats=stats,sources=sources,validation_seed=920000000,positions_per_run=327680000,steps=2500)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    (out/'README.md').write_text('# Five-seed GDN endpoint replication\n\nSeeds 185, 186, 188, 189, 190 at training contexts 512 and 4096. New seeds use the same optimizer, model, schedule, positions per step and total position budget as the earlier two-seed sweep. Batch 256 at 512 and batch 32 at 4096, each with four accumulation steps; this changes the number of independent series, not the position budget.\n\nThe new six runs are in raw/. Earlier source paths are in summary.json. The main endpoint_history figure shows seed ranges, not confidence intervals. Training curves show every seed. Evaluation uses the repeatedly inspected 512-series validation cohort; the separate state-probe study uses new disjoint fitting, tuning and test series.\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
