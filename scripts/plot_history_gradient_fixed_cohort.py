"""Compare history-gradient results and fixed-context baselines on one cohort."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--batch',required=True);args=parser.parse_args()
OUT=ROOT/'results/2026-11-30-fixed-cohort-comparison'
OUT.mkdir(exist_ok=True)
HG=ROOT/'results/2026-11-29-gdn-history-gradient'
HS=np.array([512,1024,2048,4096,8192,16384,32768,65536])
SEEDS=[185,186,188]
LABEL={'full':'GDN · full 16k backprop','detach':'GDN · carry; detach every 512','reset':'GDN · reset every 512 in training','gdn512':'GDN · trained from scratch at 512','gdn1024':'GDN · trained from scratch at 1k','gdn2048':'GDN · trained from scratch at 2k','gdn4096':'GDN · trained from scratch at 4k','transformer':'Transformer · trained from scratch at 512'}
COLOR={'full':'#0072B2','detach':'#D55E00','reset':'#009E73','gdn512':'#888888','gdn1024':'#BC80BD','gdn2048':'#8C564B','gdn4096':'#6A3D9A','transformer':'#111111'}
curves={};cohorts={};sources=[];parent={};curve_cohort={}
def reference(cohort,r,old=False):
    ref={k:np.asarray(r[k]) for k in (['theta','latent_mean','bayes_mean','lengths'] if old else ['theta','oracle','bayes','histories'])}
    if old:ref={'theta':ref['theta'],'oracle':ref['latent_mean'],'bayes':ref['bayes_mean'],'histories':ref['lengths']}
    np.testing.assert_array_equal(ref['histories'],HS)
    if cohort in cohorts:
        for k in ref:np.testing.assert_allclose(ref[k],cohorts[cohort][k],rtol=0,atol=1e-12)
    else:cohorts[cohort]=ref
    return ref

def add(arm,seed,pred,ref,cohort,path,budget):
    assert (arm,seed) not in curves and pred.shape==ref['oracle'].shape and np.isfinite(pred).all()
    curves[arm,seed]=np.mean((pred-ref['oracle'])**2,axis=0);curve_cohort[arm,seed]=cohort
    sources.append(dict(condition=arm,seed=seed,cohort_seed=cohort,series=len(pred),training_positions=budget,path=str(path.relative_to(ROOT))))

plan=json.loads((HG/'resolved_plan.json').read_text())
for c in plan['configs']:
    d=HG/'raw'/c['run_name'];m=json.loads((d/'manifest.json').read_text());s=c['training']['seed'];arm=c['arm']
    assert m['status']=='finished' and m['completed_steps']==1000 and m['training_positions']==131072000
    assert c['model']['layers']==4 and c['model']['width']==256
    r=reference(93090003,dict(np.load(d/'test_reference.npz')))
    pred=np.load(d/'test_step_1000.npz')['prediction'];add(arm,s,pred,r,93090003,d,458752000)
    np.testing.assert_allclose(curves[arm,s],[v['oracle_mse'] for v in m['test']['1000']],rtol=1e-10)
    pp=np.load(d/'test_step_0.npz')['prediction'];parent.setdefault(s,[]).append(np.mean((pp-r['oracle'])**2,axis=0))
for s,rr in parent.items():
    curves['gdn512',s]=np.mean(rr,axis=0);curve_cohort['gdn512',s]=93090003
    sources.append(dict(condition='gdn512',seed=s,cohort_seed=93090003,series=2048,training_positions=327680000,path=str(HG.relative_to(ROOT)),note='Mean of repeated parent risks; predictions are not ensembled'))

control=ROOT/'outputs/forecast_reference_train_control'/args.batch
baseline_plan=json.loads((control/'resolved_plan.json').read_text())
stream_hashes=set()
for c in baseline_plan['configs']:
    d=control/'artifacts'/c['run_name'];m=json.loads((d/'manifest.json').read_text());seed=c['training']['seed']
    arm='transformer' if c['model']['family']=='transformer_nope' else 'gdn'+str(c['training']['lengths'][0])
    assert m['status']=='finished' and m['completed_series']==2048
    assert m['model_sha256_before']==m['model_sha256_after']
    assert m['comparison_protocol_verified']==c['comparison_protocol']['reference_array_sha256']
    stream_hashes.add(m['complete_stream_sha256'])
    assert c['adapt_eval']['test_seed']==93090003 and c['training']['total_training_tokens']==327680000
    assert c['model']['layers']==4 and c['model']['width']==256
    for name,sha in c['source_sha256'].items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==sha
    r=reference(93090003,dict(np.load(d/'test_reference.npz')))
    add(arm,seed,np.load(d/'test_predictions.npz')['prediction'],r,93090003,d,327680000)
    np.testing.assert_allclose(curves[arm,seed],[x['oracle_mse'] for x in m['test']],rtol=1e-10)
    import shutil
    dest=OUT/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
    for f in d.iterdir():
        if f.is_file():shutil.copy2(f,dest/f.name)
assert len(stream_hashes)==1 and len(cohorts)==1
expected={(arm,s) for arm in LABEL for s in ([185,186,187] if arm=='transformer' else SEEDS)}
assert set(curves)==expected
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def decorate(ax):
    for i,(cohort,r) in enumerate(cohorts.items()):
        ax.plot(HS,np.mean((r['bayes']-r['oracle'])**2,axis=0),':',color='#555555',lw=1.1,alpha=.65,label='Bayes · same 2,048 series' if i==0 else None)
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(HS,['512','1k','2k','4k','8k','16k','32k','64k'])
    ax.set_xlabel('Evaluation history');ax.set_ylabel('MSE against true conditional mean');ax.grid(alpha=.18)

def draw(ax,arm,seed=None):
    ss=[s for a,s in curves if a==arm] if seed is None else [seed]
    ys=np.stack([curves[arm,s] for s in ss]);historical=arm in ['gdn512','gdn1024','gdn2048','gdn4096','transformer']
    ax.plot(HS,ys.mean(0),ls='--' if historical else '-',marker='s' if arm=='transformer' else 'o',ms=4,lw=2.2,color=COLOR[arm],label=LABEL[arm])
    if seed is None and arm in ['full','detach','reset']:ax.fill_between(HS,ys.min(0),ys.max(0),color=COLOR[arm],alpha=.08)

def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

foot=('Every curve uses the same 2,048 series and nested query prefixes (seed 93090003). Dashed lines: from-scratch baselines.\n'
      'All models use full history at inference. From-scratch models: 327.68M positions; adapted GDNs: 458.752M.')
fig,ax=plt.subplots(figsize=(12.7,8.4))
for arm in LABEL:draw(ax,arm)
decorate(ax);ax.legend(ncol=2,loc='lower left',fontsize=9)
ax.set_title('Fixed-cohort comparison · baselines and carry / detach / reset\nThree-seed means; all models use full history at inference',pad=12)
fig.text(.5,.015,foot+'\nGDN seeds 185/186/188; Transformer seeds 185/186/187. Shading shows ranges for the three adaptation arms.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.10,1,1));save(fig,'comparison_mean')
fig,axes=plt.subplots(1,3,figsize=(19,6.8),sharey=True)
for ax,s in zip(axes,SEEDS):
    for arm in LABEL:
        if (arm,s) in curves:draw(ax,arm,s)
    decorate(ax);ax.set_title(f'Seed {s}')
    if s==188:ax.text(.03,.035,'Transformer seed 188 unavailable',transform=ax.transAxes,fontsize=9)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.94),fontsize=10,frameon=False)
fig.suptitle('Fixed-cohort comparisons, separated by training seed',fontsize=17,y=.995)
fig.text(.5,.01,foot,ha='center',fontsize=10)
fig.tight_layout(rect=(0,.085,1,.78));save(fig,'comparison_by_seed')
rows=[dict(condition=arm,seed=s,history=int(h),mse=float(curves[arm,s][i]),cohort_seed=curve_cohort[arm,s]) for arm,s in curves for i,h in enumerate(HS)]
with (OUT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(complete_stream_sha256=next(iter(stream_hashes)),sources=sources,cohorts={str(k):dict(series=len(r['oracle']),bayes_mse=np.mean((r['bayes']-r['oracle'])**2,axis=0).tolist()) for k,r in cohorts.items()},mean_64k={arm:float(np.mean([v[-1] for (a,s),v in curves.items() if a==arm])) for arm in LABEL},limitations=['Adaptations have additional training positions.','Transformer mean uses 185/186/187; GDN uses 185/186/188. No Transformer seed 188 is substituted in per-seed panels.'])
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
(OUT/'README.md').write_text("""# Fixed-cohort AR(1) baseline comparison

All curves use the identical 2,048 series, seed 93090003, at nested prefixes 512 through 65,536. Data, oracle, Bayes and history arrays are checked against the existing history-gradient experiment; all 12 new evaluation workers also agree on a SHA256 hash of their complete input streams. Checkpoints and model parameter hashes are verified, and all weights remain unchanged. The original 512-trained GDN predictions already use this cohort and are reused, along with the nine completed continuation models.

This cohort is repeatedly inspected validation data. Its protocol is fixed in `config/evaluation/ar1_comparison_v1.json`. Final confirmation should use an independent unopened cohort.

At history t, the model sees transitions through y_t and predicts y_(t+1). Each longer history extends the same underlying series; it is not a different sample, and it is not a fixed forecast time with an expanding backward window. All models have identical queries at a given history length.

All models use full-history inference. GDN seeds are 185/186/188. The Transformer mean uses 185/186/187; its unavailable seed 188 is omitted from the corresponding panel. Shading spans the seeds of the continuation arms, not a confidence interval. Dashed lines denote from-scratch baselines, not a change in evaluation cohort.

The from-scratch models received 327.68M positions in 2,500 steps; the continuation models received 458.752M positions cumulatively. Matching evaluation data removes a sampling confound; it does not match these training budgets or turn the baseline comparison into a causal training intervention. The three continuation arms remain matched in starting checkpoints, training data, steps and evaluation queries.

New evaluations ran on personal Modal H100 workers with 60-minute caps and no automatic retries. No training was performed. The old cross-cohort plots remain under `results/2026-11-30-history-gradient-baselines` for provenance and are superseded by this comparison.

Reproduce with `scripts/plot_history_gradient_fixed_cohort.py --batch alex_261130_fixed_comparison_154156`. `summary.json` records sources and hashes; `metrics.csv` contains per-seed results.
""")
import shutil
shutil.copy2(control/'resolved_plan.json',OUT/'resolved_plan.json')
shutil.copy2(ROOT/'config/evaluation/ar1_comparison_v1.json',OUT/'evaluation_protocol.json')
print(json.dumps(summary['mean_64k'],indent=2))
