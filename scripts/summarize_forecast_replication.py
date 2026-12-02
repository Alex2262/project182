"""Verify shared cohorts/budgets and plot nonlinear replication and parameter swaps."""
import argparse,json,shutil,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LABEL={'original':'GDN trained 512','baseline4k':'GDN trained 4k','full':'Full fine-tuning','keys':'K-only fine-tuning','keys_scalar':'K + one decay scalar','transformer_eval':'Transformer trained 512'}
COLOR={'original':'#999999','baseline4k':'#8056aa','full':'#0072B2','keys':'#CC79A7','keys_scalar':'#D55E00','transformer_eval':'#222222'}
SWAPLABEL={'keys0_decay0':'Original K, original decay','keys1_decay0':'Adapted K, original decay','keys0_decay1':'Original K, adapted decay','keys1_decay1':'Adapted K, adapted decay'}
SWAPCOLOR=dict(zip(SWAPLABEL,['#999999','#CC79A7','#009E73','#D55E00']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def style(ax,hs):
 ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k']);ax.grid(alpha=.2);ax.set_xlabel('Evaluation history');ax.set_ylabel('MSE against true conditional mean')
def save(out,name):
 for ext in ['png','pdf']:plt.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
 plt.close()
def copyraw(d,out):
 dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
 for f in d.iterdir():
  if f.is_file():shutil.copy2(f,dest/f.name)
def swaps(batch):
 control=ROOT/'outputs/forecast_reference_train_control'/batch;plan=json.loads((control/'resolved_plan.json').read_text())
 out=ROOT/'results/2026-11-28-gdn-parameter-swaps';out.mkdir(exist_ok=True);curves={};ref=None;checks=[]
 for c in plan['configs']:
  d=control/'artifacts'/c['run_name'];m=json.loads((d/'manifest.json').read_text());assert m['status']=='finished'
  for name,sha in m['config']['source_sha256'].items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==sha
  r=dict(np.load(d/'reference.npz'))
  if ref is None:ref=r
  else:
   for k in ref:np.testing.assert_array_equal(ref[k],r[k])
  s=c['training']['seed'];assert set(m['completed_variants'])==set(SWAPLABEL)
  for v in SWAPLABEL:
   p=np.load(d/f'{v}.npz')['prediction'];assert np.isfinite(p).all()
   curves[s,v]=((p-r['oracle'][...,None])**2).mean(0)
  checks.append(dict(seed=s,decay_multiplier=m['decay_multiplier'],worker_seconds=m['elapsed_seconds']))
  copyraw(d,out)
 hs=ref['histories'];bayes=((ref['bayes']-ref['oracle'])**2).mean(0)
 fig,axes=plt.subplots(1,3,figsize=(17,5),sharey=True)
 for ax,s in zip(axes,[185,186,188]):
  for v in SWAPLABEL:ax.plot(hs,curves[s,v][:,0],'o-',color=SWAPCOLOR[v],label=SWAPLABEL[v])
  ax.plot(hs,bayes,'k:',label='Bayes');style(ax,hs);ax.set_title(f'Seed {s}')
 axes[0].legend(fontsize=8);fig.suptitle('AR(1) · within-seed parameter swaps · 2,048 fresh series\nNo additional training; full-history inference');fig.tight_layout();save(out,'history_by_seed')
 fig,axes=plt.subplots(1,2,figsize=(14,5))
 for j,ax in enumerate(axes):
  for v in SWAPLABEL:
   yy=np.stack([curves[s,v][:,j] for s in [185,186,188]])
   ax.plot(hs,yy.mean(0),'o-',color=SWAPCOLOR[v],label=SWAPLABEL[v]);ax.fill_between(hs,yy.min(0),yy.max(0),color=SWAPCOLOR[v],alpha=.08)
  if j==0:ax.plot(hs,bayes,'k:',label='Bayes, full')
  style(ax,hs);ax.set_title(['Full history','Replay latest 512'][j])
 axes[0].legend(fontsize=8);fig.suptitle('AR(1) parameter swaps · means and ranges over three seeds');fig.tight_layout();save(out,'history_mean')
 rows=[dict(seed=s,variant=v,history=int(h),full_mse=float(y[j,0]),suffix_mse=float(y[j,1])) for (s,v),y in curves.items() for j,h in enumerate(hs)]
 (out/'summary.json').write_text(json.dumps(dict(metrics=rows,checks=checks),indent=2));shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 (out/'README.md').write_text('# AR(1) within-seed parameter swaps\n\nCross original/adapted all-layer key projections with original/learned shared log-decay scalar from jointly adapted checkpoints. Three seeds, 2048 fresh series (93080003), full and latest512 inference at identical queries. Every other parameter is checked against the original checkpoint; every prediction starts from fresh state. No optimization. Shading is the range over seeds, not a confidence interval. These rollbacks test dependence of a jointly learned solution on each component; independently trained K-only controls answer a different question.\n')
 print(json.dumps([r for r in rows if r['history']==65536],indent=2))
def nonlinear(batch,retry_batch=None):
 control=ROOT/'outputs/forecast_reference_train_control'/batch;plan=json.loads((control/'resolved_plan.json').read_text())
 out=ROOT/'results/2026-11-28-nonlinear-replication';out.mkdir(exist_ok=True);curves={};refs={};man={};sw={};checks=[];hashes={};initial=[]
 retry_map={}
 if retry_batch:
  retry_root=ROOT/'outputs/forecast_reference_train_control'/retry_batch
  retry_plan=json.loads((retry_root/'resolved_plan.json').read_text())
  retry_map={c['retry_of']:retry_root/'artifacts'/c['run_name'] for c in retry_plan['configs']}
  shutil.copy2(retry_root/'resolved_plan.json',out/'retry_plan.json')
 for c in plan['configs']:
  folder=retry_map.get(c['run_name'],control/'artifacts'/c['run_name']);m=json.loads((folder/'manifest.json').read_text());assert m['status']=='finished'
  for name,sha in m['config']['source_sha256'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha
  for field in ['model','data','recipe']:assert m['config'][field]==c[field]
  d=c['data']['dimension'];s=c['training']['seed'];arm=c['arm'];r=dict(np.load(folder/'test_reference.npz'))
  if d in refs:
   for k in r:np.testing.assert_array_equal(refs[d][k],r[k])
  else:refs[d]=r
  step=2500 if arm in ['baseline4k','transformer_eval'] else 1000
  p=np.load(folder/f'test_step_{step}.npz')['prediction'];assert np.isfinite(p).all();curves[d,s,arm]=((p-r['oracle'][...,None])**2).mean(0);man[d,s,arm]=m
  if arm not in ['baseline4k','transformer_eval']:
   orig=np.load(folder/'test_step_0.npz')['prediction'];oc=((orig-r['oracle'][...,None])**2).mean(0)
   if (d,s,'original') in curves:initial.append(dict(dimension=d,seed=s,arm=arm,max_relative_mse_difference=float(np.max(np.abs(oc-curves[d,s,'original'])/curves[d,s,'original']))))
   else:curves[d,s,'original']=oc
   hashes.setdefault(d,set()).add(m['training_data_sha256'])
  if arm!='transformer_eval':
   assert m['completed_steps']==step and m['training_positions']==c['recipe']['total_training_tokens']
   assert m['frozen_sha256_before']==m['frozen_sha256_after']
  if arm=='keys_scalar':
   for v in SWAPLABEL:
    pp=np.load(folder/f'swap_{v}.npz')['prediction'];sw[d,s,v]=((pp-r['oracle'][...,None])**2).mean(0)
  checks.append(dict(dimension=d,seed=s,arm=arm,worker_seconds=m['elapsed_seconds'],parameters=m['trainable_parameters']))
  copyraw(folder,out)
 assert all(len(v)==1 for v in hashes.values())
 hs=refs[8]['histories'];bayes={d:((r['bayes']-r['oracle'])**2).mean(0) for d,r in refs.items()}
 fig,axes=plt.subplots(1,2,figsize=(15,6))
 for ax,d in zip(axes,[8,32]):
  for a in LABEL:
   yy=np.stack([curves[d,s,a][:,0] for s in [185,186]])
   ax.plot(hs,yy.mean(0),'o-',label=LABEL[a],color=COLOR[a]);ax.fill_between(hs,yy.min(0),yy.max(0),color=COLOR[a],alpha=.07)
  ax.plot(hs,bayes[d],'k:',label='Bayes');style(ax,hs);ax.set_title(f'{d} nonlinear features')
 axes[0].legend(fontsize=8);fig.suptitle('Nonlinear forecasting · means and ranges over two seeds\nAdaptation: 16k history, 1,000 steps, 131.072M added positions');fig.tight_layout(rect=[0,.04,1,1]);fig.text(.5,.01,'Base models: 327.68M positions; adapted models: 458.752M cumulative positions. Panel y-axis ranges differ.',ha='center',fontsize=9);save(out,'history_mean')
 fig,axes=plt.subplots(2,2,figsize=(15,10))
 for row,d in enumerate([8,32]):
  for col,s in enumerate([185,186]):
   ax=axes[row,col]
   for a in LABEL:ax.plot(hs,curves[d,s,a][:,0],'o-',label=LABEL[a],color=COLOR[a])
   ax.plot(hs,bayes[d],'k:',label='Bayes');style(ax,hs);ax.set_title(f'{d} features · seed {s}')
 axes[0,0].legend(fontsize=8);fig.tight_layout();save(out,'history_by_seed')
 fig,axes=plt.subplots(1,2,figsize=(15,6))
 for ax,d in zip(axes,[8,32]):
  for a in ['original','baseline4k','full','keys','keys_scalar']:
   yy=np.stack([curves[d,s,a] for s in [185,186]]).mean(0)
   ax.plot(hs,yy[:,0],'o-',label=LABEL[a],color=COLOR[a]);ax.plot(hs,yy[:,1],ls='--',color=COLOR[a],alpha=.7)
  style(ax,hs);ax.set_title(f'{d} features')
 axes[0].legend(fontsize=8);fig.suptitle('Solid: full history; dashed: latest 512 at the same query');fig.tight_layout();save(out,'history_replay')
 fig,axes=plt.subplots(2,2,figsize=(14,9))
 for row,d in enumerate([8,32]):
  for col,s in enumerate([185,186]):
   ax=axes[row,col]
   for a in ['full','keys','keys_scalar']:
    v=man[d,s,a]['validation'];steps=sorted(map(int,v));ax.plot(steps,[v[str(st)][-1][0] for st in steps],'o-',color=COLOR[a],label=LABEL[a])
   ax.set_yscale('log');ax.set_xlabel('Adaptation steps');ax.set_ylabel('64k validation MSE');ax.set_title(f'{d} features · seed {s}');ax.grid(alpha=.2)
 axes[0,0].legend(fontsize=8);fig.tight_layout();save(out,'learning_curves')
 fig,axes=plt.subplots(2,2,figsize=(15,10))
 for row,d in enumerate([8,32]):
  for col,s in enumerate([185,186]):
   ax=axes[row,col]
   for v in SWAPLABEL:ax.plot(hs,sw[d,s,v][:,0],'o-',color=SWAPCOLOR[v],label=SWAPLABEL[v])
   ax.plot(hs,bayes[d],'k:',label='Bayes');style(ax,hs);ax.set_title(f'{d} features · seed {s}')
 axes[0,0].legend(fontsize=8);fig.suptitle('Nonlinear within-seed parameter swaps · no additional training');fig.tight_layout();save(out,'parameter_swaps')
 rows=[dict(dimension=d,seed=s,condition=a,history=int(h),full_mse=float(y[j,0]),suffix_mse=float(y[j,1])) for (d,s,a),y in curves.items() for j,h in enumerate(hs)]
 swaps_rows=[dict(dimension=d,seed=s,variant=a,history=int(h),full_mse=float(y[j,0]),suffix_mse=float(y[j,1])) for (d,s,a),y in sw.items() for j,h in enumerate(hs)]
 (out/'summary.json').write_text(json.dumps(dict(metrics=rows,swap_metrics=swaps_rows,checks=checks,initial_prediction_checks=initial),indent=2));shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'README.md').write_text('# Nonlinear forecasting replication\n\nTwo Fourier-transition tasks (8 and 32 features), seeds185/186. Four layers, width256. Sixteen training jobs: four 4k-from-scratch baselines, twelve 16k adaptations (full, all keys, all keys plus one shared log-decay scalar). Four frozen Transformer evaluations.\n\nBase training uses2500 steps and327.68M positions. Adaptation starts from existing512-trained parents, adds1000 steps and131.072M positions. These separately trained baselines and adapted models have different cumulative budgets. The resolved recipe field specifies this run; training fields retained from source manifests describe parent training. Fresh Adam; all-position noisy-target MSE; fixed schedules; no checkpoint selection. Adaptation streams match across arms and seeds within each task, verified by data hashes. All runs use personal A10080GB.\n\nShared fresh evaluation:2048 series seed93070003, separate512-series validation93070001. Exact full-history Gaussian posterior in known Fourier features, evaluated in float64 and checked against sequential Bayesian updating. Models see raw transitions, not Fourier features. Main metric is error against the true conditional mean. No suffix Bayes curve is claimed. Curves show means and ranges over two training seeds; ranges are not confidence intervals. Final checkpoint is primary. Numerical starting-prediction differences are recorded, not assumed absent.\n\nParameter swaps cross original/adapted keys with zero/learned shared decay scalar from each jointly trained checkpoint, with all other parameters verified fixed; fresh state for every prediction. No additional optimization. Raw predictions, training logs, source snapshots and resolved configurations are included.\n')
 print(json.dumps([r for r in rows if r['history']==65536],indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--batch',required=True);p.add_argument('--kind',choices=['swaps','nonlinear'],required=True);p.add_argument('--retry-batch');a=p.parse_args();swaps(a.batch) if a.kind=='swaps' else nonlinear(a.batch,a.retry_batch)
