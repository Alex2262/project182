"""Matched 1000-step K-only controls against completed scalar and full adaptations."""
import json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'results/2026-11-28-gdn-keys-only';out.mkdir(exist_ok=True)
control=ROOT/'outputs/forecast_reference_train_control/alex_261128_gdn_keys_only_174106'
plan=json.loads((control/'resolved_plan.json').read_text());seeds=[185,186,188]
curves={};validation={};checks=[]
for c in plan['configs']:
 d=control/'artifacts'/c['run_name'];m=json.loads((d/'manifest.json').read_text());s=c['training']['seed']
 assert m['status']=='finished' and m['completed_steps']==1000
 assert m['frozen_parameter_sha256_before']==m['frozen_parameter_sha256_after']
 r=dict(np.load(d/'test_reference.npz'));hs=r['histories'];oracle=r['oracle'];bayes=((r['bayes']-oracle)**2).mean(0)
 for a,step in [('original',0),('keys',1000)]:curves[a,s]=((np.load(d/f'test_step_{step}.npz')['prediction']-oracle)**2).mean(0)
 validation['keys',s]=m['validation'];checks.append(dict(seed=s,training_hash=m['training_data_sha256'],worker_seconds=m['elapsed_seconds']))
 dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
 for f in d.iterdir():
  if f.is_file():shutil.copy2(f,dest/f.name)
 for label,folder in [('scalar',f'results/2026-11-28-gdn-scalar-decay/raw/*all_keys_global_decay_s{s}'),('key_alpha',f'results/2026-11-27-gdn-adaptation-context/raw/*key_alpha_l16384_s{s}'),('full',f'results/2026-11-27-gdn-adaptation-context/raw/*full_l16384_s{s}')]:
  matches=list(ROOT.glob(folder));assert len(matches)==1;q=matches[0];mm=json.loads((q/'manifest.json').read_text())
  assert mm['training_data_sha256']==m['training_data_sha256'] and mm['config']['checkpoint_sha256']==c['checkpoint_sha256']
  rr=dict(np.load(q/'test_reference.npz'))
  for k in r:np.testing.assert_array_equal(r[k],rr[k])
  curves[label,s]=((np.load(q/'test_step_1000.npz')['prediction']-oracle)**2).mean(0)
  validation[label,s]=mm['validation']
# Existing frozen matched-cohort baselines.
for folder in ['2026-11-26-gdn-projection-adaptation','2026-11-27-gdn-localization']:
 for p in (ROOT/'results'/folder/'raw').glob('*/manifest.json'):
  m=json.loads(p.read_text());c=m['config']
  if c.get('kind')!='matched_baseline_evaluation':continue
  label='transformer' if c['model']['family']=='transformer_nope' else 'gdn4k';s=c['training']['seed']
  if label=='gdn4k' and s not in seeds:continue
  rr=dict(np.load(p.parent/'test_reference.npz'))
  np.testing.assert_array_equal(rr['oracle'],oracle)
  curves[label,s]=((np.load(p.parent/'test_predictions.npz')['prediction']-oracle)**2).mean(0)
labels={'original':'Original GDN, trained 512','keys':'K only','scalar':'K + one decay scalar','key_alpha':'K + a_proj','full':'Full adaptation','gdn4k':'GDN, trained 4k','transformer':'Transformer, trained 512'}
colors={'original':'#999999','keys':'#CC79A7','scalar':'#D55E00','key_alpha':'#009E73','full':'#0072B2','gdn4k':'#8056aa','transformer':'#222222'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def style(ax):
 ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k']);ax.set_xlabel('Evaluation history');ax.set_ylabel('MSE against true conditional mean');ax.grid(alpha=.2)
def save(name):
 for ext in ['png','pdf']:plt.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
 plt.close()
fig,ax=plt.subplots(figsize=(10,6))
for label in labels:
 ys=np.stack([v for (a,s),v in curves.items() if a==label]);ax.plot(hs,ys.mean(0),'o-',color=colors[label],label=labels[label],ls='--' if label in ['full','gdn4k','transformer'] else '-')
ax.plot(hs,bayes,'k:',label='Bayes');style(ax);ax.legend(ncol=2,fontsize=9);ax.set_title('16k adaptation · 1,000 steps · 131.072M added positions\nMean over three seeds; same 2,048 evaluation series');fig.tight_layout();save('history_mean')
fig,axes=plt.subplots(1,3,figsize=(17,4.7),sharey=True)
for ax,s in zip(axes,seeds):
 for a in ['original','keys','scalar','key_alpha','full']:ax.plot(hs,curves[a,s],'o-',label=labels[a],color=colors[a])
 ax.plot(hs,bayes,'k:',label='Bayes');style(ax);ax.set_title(f'Seed {s}')
axes[0].legend(fontsize=8);fig.tight_layout();save('history_by_seed')
fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
for ax,s in zip(axes,seeds):
 for a in ['keys','scalar','key_alpha','full']:
  v=validation[a,s];steps=sorted(map(int,v));ax.plot(steps,[v[str(st)][-1]['oracle_mse'] for st in steps],'o-',label=labels[a],color=colors[a])
 ax.set_yscale('log');ax.set_xlabel('Adaptation steps');ax.set_ylabel('64k validation MSE');ax.set_title(f'Seed {s}');ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.tight_layout();save('learning_curves')
rows=[dict(condition=a,seed=s,history=int(h),mse=float(v[j])) for (a,s),v in curves.items() for j,h in enumerate(hs)]
summary=dict(metrics=rows,checks=checks);(out/'summary.json').write_text(json.dumps(summary,indent=2));shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
means={a:float(np.mean([v[-1] for (aa,s),v in curves.items() if aa==a])) for a in labels}
(out/'README.md').write_text('# Matched K-only controls\n\nThree seeds 185/186/188; all-layer key projections only. Same 16k context, 1000-step schedule, 131.072M additional positions, parent checkpoints and data hashes as K plus scalar. New controls and scalar runs use personal A100 80GB; historical K+a_proj/full controls used H100. No claim of hardware-invariant small differences. Evaluation cohort is shared and repeatedly inspected. Transformer uses seeds185/186/187; separately trained 4k GDN uses185/186/188. The separately trained baselines have different total training budgets.\n\n64k mean errors:\n'+json.dumps(means,indent=2)+'\n')
print(json.dumps(means,indent=2))
