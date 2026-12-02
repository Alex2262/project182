"""Compare every released 4x256 Transformer run from saved predictions; no GPUs."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
GROUPS = [
    ('40k steps · LR 1e−4', '2026-11-24-reference4x256-40k', 40000, .0001, '#2166ac'),
    ('40k steps · LR 3e−4', '2026-11-24-reference4x256-40k', 40000, .0003, '#7b3294'),
    ('80k steps · LR 1e−4', '2026-11-24-long-context-adaptation', 80000, .0001, '#009e73'),
]
rows, runs, groups, ref, checks = [], [], [], None, []
for label, folder, budget, lr, color in GROUPS:
    selected = []
    for manifest in sorted((ROOT / 'results' / folder / 'raw').glob('*/manifest.json')):
        m = json.loads(manifest.read_text()); c = m['config']; model = c['model']; tr = c['training']
        if model['family'] != 'transformer_nope' or tr['learning_rate'] != lr:
            continue
        assert model['layers'] == 4 and model['width'] == 256
        assert m['status'] == 'finished' and m['completed_steps'] == budget
        assert tr['lengths'] == [64, 2048] and tr['tokens_per_step'] == 8192
        d = manifest.parent
        with np.load(d/'reference.npz') as z: current = {k:z[k] for k in z.files}
        if ref is None: ref = current
        for key in ['theta', 'latent_mean', 'lengths']:
            np.testing.assert_array_equal(ref[key], current[key])
        for key in ['bayes_mean', 'window_bayes_mean']:
            np.testing.assert_allclose(ref[key], current[key], atol=1e-12, rtol=0)
        curves = {}
        for step in tr['checkpoint_steps']:
            p = d/f'predictions_step_{step}.npz'
            with np.load(p) as z:
                pred = z['prediction']; origins = z['origins']
            assert pred.shape == (512, 6, 2) and np.isfinite(pred).all()
            np.testing.assert_array_equal(origins, ref['lengths'])
            np.testing.assert_array_equal(pred[:,0,0],pred[:,0,1])
            error = ((pred-ref['latent_mean'][:,:,None])**2).mean(0)
            stored = json.loads((d/f'metrics_step_{step}.json').read_text())['rows']
            np.testing.assert_allclose(error, [[x['full_error'],x['window_error']] for x in stored], atol=1e-14, rtol=0)
            curves[step] = error
            checks.append({'path':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
            for j, origin in enumerate(origins):
                for k, policy in enumerate(['full', 'latest_2048']):
                    rows.append(dict(run=d.name, budget=budget, peak_lr=lr, seed=tr['seed'], step=step,
                                     history=int(origin), policy=policy, mse=float(error[j,k])))
        q = json.loads((d/'quick_validation.json').read_text())
        for item in q:
            if item['step'] in curves:
                np.testing.assert_allclose(item['conditional_mean_mse'],curves[item['step']][0,0],atol=1e-12,rtol=0)
        record = dict(name=d.name, seed=tr['seed'], curves=curves, quick=q)
        selected.append(record)
        runs.append(dict(run=d.name, group=label, seed=tr['seed'], budget=budget,
                         peak_lr=lr, parameters=m['model']['parameters'], data_seed=tr['effective_data_seed']))
    assert len(selected) == (3 if budget==40000 else 2)
    groups.append((label,budget,lr,color,selected))

plt.rcParams.update({'font.size':12, 'axes.spines.top':False, 'axes.spines.right':False, 'figure.dpi':170})
x=ref['lengths']; bayes=((ref['bayes_mean']-ref['latent_mean'])**2).mean(0)
window_bayes=((ref['window_bayes_mean']-ref['latent_mean'])**2).mean(0)
def axes(ax):
    ax.set_xscale('log',base=2); ax.set_yscale('log'); ax.set_xticks(x,[f'{n//1024}k' for n in x]); ax.grid(alpha=.2)
    ax.set_xlabel('Observed history at evaluation')
    ax.set_ylabel('MSE against true conditional mean')
def save(fig,name,footer):
    fig.text(.5,.012,footer,ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.08,1,1))
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)

fig,ax=plt.subplots(figsize=(11,6.9))
for label,budget,lr,color,selected in groups:
    a=np.stack([r['curves'][budget] for r in selected])
    ax.plot(x,a[:,:,0].mean(0),color=color,lw=2.5,marker='o',label=f'{label} (n={len(selected)})')
    ax.fill_between(x,a[:,:,0].min(0),a[:,:,0].max(0),color=color,alpha=.10)
    ax.plot(x,a[:,:,1].mean(0),color=color,lw=1.8,ls='--')
ax.plot(x,bayes,color='#222',lw=1.9,marker='.',label='Bayes · full history')
ax.plot(x,window_bayes,color='#777',lw=1.5,ls='--',label='Bayes · latest 2k')
axes(ax); ax.set_title('All depth-4, width-256 Transformer baselines',pad=14)
ax.legend(fontsize=10,loc='lower left')
save(fig,'transformer_endpoints','Solid = full history; dashed = latest-2k replay. Shading = min–max across training seeds, not confidence intervals.\nSame 512 validation series; 40k uses seeds 185–187, 80k uses 185–186. All runs trained on 64 / 2k histories.')

fig,axs=plt.subplots(1,3,figsize=(15.5,5.7),sharey=True)
for ax,(label,budget,lr,color,selected) in zip(axs,groups):
    for r,c in zip(selected,['#2166ac','#d95f02','#1b9e77']):
        ax.plot(x,r['curves'][budget][:,0],color=c,marker='o',lw=2,label=f"Seed {r['seed']}")
        ax.plot(x,r['curves'][budget][:,1],color=c,ls='--',lw=1.4,alpha=.65)
    ax.plot(x,bayes,color='#333',ls=':',label='Bayes · full')
    axes(ax); ax.set_title(label); ax.legend(fontsize=9)
    if ax!=axs[0]:ax.set_ylabel('')
save(fig,'transformer_individual_seeds','Each line is one trained model on the same 512 validation series. Solid = full history; dashed = latest 2k.\nFresh 80k runs use an 80k cosine schedule; they are not continuations of the 40k checkpoints.')

fig,ax=plt.subplots(figsize=(10,5.8))
for label,budget,lr,color,selected in groups:
    steps=sorted(set.intersection(*[{q['step'] for q in r['quick']} for r in selected]))
    a=np.array([[next(q['conditional_mean_mse'] for q in r['quick'] if q['step']==s) for s in steps] for r in selected])
    ax.plot(steps,a.mean(0),color=color,lw=2,marker='o',ms=3,label=f'{label} (n={len(selected)})')
    ax.fill_between(steps,a.min(0),a.max(0),color=color,alpha=.1)
ax.axhline(bayes[0],color='#333',ls=':',label='Bayes at 2k')
ax.set_yscale('log');ax.set_xticks([10000,20000,40000,60000,80000],['10k','20k','40k','60k','80k'])
ax.set_xlabel('Training steps');ax.set_ylabel('2k-history MSE against true conditional mean')
ax.set_title('Transformer learning curves · 4 layers × width 256');ax.grid(alpha=.2);ax.legend(fontsize=10)
save(fig,'transformer_learning','Means and min–max seed ranges on the same 512 validation series. Each run uses linear warmup + cosine decay.\nThe 40k and 80k schedules differ; a step-count comparison also changes the learning-rate trajectory.')

fig,axs=plt.subplots(1,3,figsize=(15.5,5.7),sharey=True)
for ax,(label,budget,lr,color,selected) in zip(axs,groups):
    for step,c in zip(sorted(selected[0]['curves']),['#c994c7','#756bb1','#045a8d']):
        a=np.stack([r['curves'][step][:,0] for r in selected])
        ax.plot(x,a.mean(0),color=c,marker='o',lw=2,label=f'{step//1000}k checkpoint')
        ax.fill_between(x,a.min(0),a.max(0),color=c,alpha=.07)
    ax.plot(x,bayes,color='#333',ls=':',label='Bayes')
    axes(ax);ax.set_title(label);ax.legend(fontsize=9)
    if ax!=axs[0]:ax.set_ylabel('')
save(fig,'transformer_all_checkpoints','Every released long-history checkpoint of all eight depth-4 Transformer runs. Full-history inference only.\nMeans and min–max seed ranges; identical 512-series cohort. Panel titles specify the full training schedule.')

with (OUT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for label,budget,lr,color,selected in groups:
    a=np.stack([r['curves'][budget] for r in selected])
    item=dict(group=label,seeds=[r['seed'] for r in selected],mse_2k=float(a[:,0,0].mean()),
              mse_64k_full=float(a[:,-1,0].mean()),mse_64k_suffix=float(a[:,-1,1].mean()),
              bayes_ratio_64k=float(a[:,-1,0].mean()/bayes[-1]))
    summary.append(item)
(OUT/'summary.json').write_text(json.dumps({'groups':summary,'runs':runs,'bayes_full':bayes.tolist(),
    'verification':{'predictions_recomputed':True,'shared_validation_cohort':True,'prediction_files':checks}},indent=2)+'\n')
print(json.dumps(summary,indent=2))
# Same-seed budget comparison, keeping the difference in schedules explicit.
a=np.stack([r['curves'][40000] for r in groups[0][-1] if r['seed'] in [185,186]])
b=np.stack([r['curves'][80000] for r in groups[2][-1]])
print('Matched seeds 185/186, 40k vs 80k endpoint MSE at 2k/64k:',a.mean(0)[[0,-1],0].tolist(),b.mean(0)[[0,-1],0].tolist())
