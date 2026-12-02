"""Verify and plot completed scalar-decay adaptations against matched controls."""
import argparse,json,shutil,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188];ARMS=['all_global_decay','all_keys_global_decay','all_keys_head_decay']
LABEL={'original':'Original 512-trained GDN','all_global_decay':'One decay scalar','all_keys_global_decay':'K + one decay scalar','all_keys_head_decay':'K + 16 decay scalars','key_alpha':'K + a_proj','full':'Full adaptation','transformer':'Transformer, trained 512','gdn4k':'GDN, trained 4k'}
COLOR={'original':'#888888','all_global_decay':'#AA4499','all_keys_global_decay':'#D55E00','all_keys_head_decay':'#009E73','key_alpha':'#0072B2','full':'#555555','transformer':'#222222','gdn4k':'#7A3E9D'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.loads((control/'resolved_plan.json').read_text())
 out=ROOT/'results/2026-11-28-gdn-scalar-decay';out.mkdir(exist_ok=True)
 pred={};logs={};man={};ref=None;digests=set();checks=[];initial_checks=[]
 def reference(d):
  nonlocal ref
  r=dict(np.load(d/'test_reference.npz'))
  if ref is None:ref=r
  else:
   for k in r:np.testing.assert_array_equal(ref[k],r[k])
  return r
 for c in plan['configs']:
  d=control/'artifacts'/c['run_name'];m=json.loads((d/'manifest.json').read_text());assert m['status']=='finished' and m['completed_steps']==1000
  reference(d);s=c['training']['seed'];arm=c['arm'];man[arm,s]=m
  assert m['frozen_parameter_sha256_before']==m['frozen_parameter_sha256_after']
  assert sorted(m['trainable_names'])==c['expected_trainable_names']
  assert m['training_positions']==131072000 and m['series_consumed']==8000
  digests.add(m['training_data_sha256'])
  p=np.load(d/'test_step_0.npz')['prediction']
  if ('original',s) in pred:
   q=pred['original',s];pe=((p-ref['oracle'])**2).mean(0);qe=((q-ref['oracle'])**2).mean(0)
   initial_checks.append(dict(seed=s,arm=arm,reference='same_seed_first_new_run',max_prediction_difference=float(np.abs(p-q).max()),rms_prediction_difference=float(np.sqrt(((p-q)**2).mean())),max_relative_mse_difference=float(np.max(np.abs(pe-qe)/qe))))
  else:pred['original',s]=p
  pred[arm,s]=np.load(d/'test_step_1000.npz')['prediction'];logs[arm,s]=json.loads((d/'training.json').read_text())
  assert len(logs[arm,s])==1000 and np.isfinite([x['loss'] for x in logs[arm,s]]).all()
  assert m['trainable_parameters']==(1 if arm=='all_global_decay' else 262144+(16 if arm=='all_keys_head_decay' else 1))
  checks.append(dict(arm=arm,seed=s,parameters=m['trainable_parameters'],elapsed_seconds=m['elapsed_seconds'],decay_multipliers=m['decay_multipliers']))
  dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
  for f in d.iterdir():
   if f.is_file():shutil.copy2(f,dest/f.name)
 assert len(digests)==1
 for s in SEEDS:
  for arm in ['key_alpha','full']:
   d=ROOT/f'results/2026-11-27-gdn-adaptation-context/raw/alex_261127_gdn_adapt_context_223234_{arm}_l16384_s{s}'
   m=json.loads((d/'manifest.json').read_text());reference(d);assert m['training_data_sha256'] in digests
   assert m['config']['checkpoint_sha256']==man['all_global_decay',s]['config']['checkpoint_sha256']
   pp=pred['original',s];qq=np.load(d/'test_step_0.npz')['prediction'];pe=((pp-ref['oracle'])**2).mean(0);qe=((qq-ref['oracle'])**2).mean(0)
   initial_checks.append(dict(seed=s,arm=arm,reference='historical_H100',max_prediction_difference=float(np.abs(pp-qq).max()),rms_prediction_difference=float(np.sqrt(((pp-qq)**2).mean())),max_relative_mse_difference=float(np.max(np.abs(pe-qe)/qe))))
   pred[arm,s]=np.load(d/'test_step_1000.npz')['prediction']
 for folder in ['2026-11-26-gdn-projection-adaptation','2026-11-27-gdn-localization']:
  for d in (ROOT/'results'/folder/'raw').glob('*'):
   if not (d/'manifest.json').exists():continue
   m=json.loads((d/'manifest.json').read_text());c=m['config']
   if c['kind']!='matched_baseline_evaluation':continue
   arm='transformer' if c['model']['family']=='transformer_nope' else 'gdn4k';s=c['training']['seed']
   if arm=='gdn4k' and s not in SEEDS:continue
   reference(d)
   assert m['status']=='finished' and m['completed_series']==2048 and m['model_sha256_before']==m['model_sha256_after']
   pred[arm,s]=np.load(d/'test_predictions.npz')['prediction']
 hs=ref['histories'];errors={k:(p-ref['oracle'])**2 for k,p in pred.items()};curves={k:e.mean(0) for k,e in errors.items()}
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 def save(name):
  for ext in ['png','pdf']:plt.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close()
 def decorate(ax):
  ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k']);ax.grid(alpha=.2);ax.set_xlabel('Evaluation history');ax.set_ylabel('MSE against true conditional mean')
 fig,axes=plt.subplots(1,3,figsize=(17,4.8),sharey=True)
 for ax,s in zip(axes,SEEDS):
  for arm in ['original']+ARMS+['key_alpha','full']:
   ax.plot(hs,curves[arm,s],marker='o',color=COLOR[arm],label=LABEL[arm],ls='--' if arm=='full' else '-')
  ax.plot(hs,((ref['bayes']-ref['oracle'])**2).mean(0),'k:',label='Bayes');decorate(ax);ax.set_title(f'Seed {s}')
 axes[0].legend(fontsize=8);fig.suptitle('16k adaptation · 1,000 steps · 131.072M additional positions');fig.tight_layout();save('history_by_seed')
 fig,ax=plt.subplots(figsize=(10,6))
 for arm in LABEL:
  ys=np.stack([v for (a,s),v in curves.items() if a==arm]) if any(a==arm for a,s in curves) else None
  if ys is None:continue
  ax.plot(hs,ys.mean(0),marker='o',color=COLOR[arm],label=LABEL[arm],ls='--' if arm in ['full','gdn4k','transformer'] else '-')
 ax.plot(hs,((ref['bayes']-ref['oracle'])**2).mean(0),'k:',label='Bayes');decorate(ax);ax.legend(fontsize=9,ncol=2);ax.set_title('16k adaptation · 1,000 steps · mean over three seeds');fig.tight_layout();save('history_mean')
 fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
 for ax,s in zip(axes,SEEDS):
  for arm in ARMS:
   m=man[arm,s];steps=sorted(map(int,m['validation']));ys=[m['validation'][str(st)][-1]['oracle_mse'] for st in steps]
   ax.plot(steps,ys,'o-',color=COLOR[arm],label=LABEL[arm])
  ax.set_yscale('log');ax.set_xlabel('Adaptation steps');ax.set_ylabel('64k validation MSE');ax.set_title(f'Seed {s}');ax.grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.tight_layout();save('learning_curves')
 fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
 for ax,s in zip(axes,SEEDS):
  for arm in ARMS[:2]:
   rows=logs[arm,s];ax.plot([r['step'] for r in rows],[r['decay_multipliers'][0] for r in rows],label=LABEL[arm],color=COLOR[arm])
  ax.axhline(1,color='k',ls=':');ax.set_xlabel('Adaptation steps');ax.set_ylabel('Decay rate multiplier exp(s)');ax.set_yscale('log');ax.set_title(f'Seed {s}');ax.grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.suptitle('Below 1 means slower scalar forgetting');fig.tight_layout();save('global_multipliers')
 fig,axes=plt.subplots(1,3,figsize=(13,4))
 for ax,s in zip(axes,SEEDS):
  z=np.array(man['all_keys_head_decay',s]['decay_multipliers']);im=ax.imshow(np.log2(z),cmap='RdBu',vmin=-4,vmax=4)
  for l in range(4):
   for h in range(4):ax.text(h,l,f'{z[l,h]:.2f}',ha='center',va='center')
  ax.set_xticks(range(4),['H1','H2','H3','H4']);ax.set_yticks(range(4),['L1','L2','L3','L4']);ax.set_title(f'Seed {s}')
 fig.colorbar(im,ax=axes,label='log2(decay multiplier)',shrink=.7);fig.suptitle('K + per-head decay · learned multipliers');save('head_multipliers')
 rows=[dict(condition=a,seed=s,history=int(h),mse=float(v[j])) for (a,s),v in curves.items() for j,h in enumerate(hs)]
 rng=np.random.default_rng(93060004);idx=rng.integers(0,len(ref['oracle']),(1000,len(ref['oracle'])));paired=[]
 for s in SEEDS:
  for arm in ARMS:
   d=errors[arm,s][:,-1]-errors['key_alpha',s][:,-1]
   paired.append(dict(seed=s,condition=arm,reference='key_alpha',mse_difference=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist()))
 summary=dict(metrics=rows,checks=checks,initial_prediction_checks=initial_checks,paired64k=paired,worker_hours=sum(x['elapsed_seconds'] for x in checks)/3600)
 (out/'summary.json').write_text(json.dumps(summary,indent=2));shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 (out/'README.md').write_text('''# Scalar decay adaptation

Nine personal A100-80GB runs, three arms by seeds 185/186/188. All start from original fixed-512 GDNs (4 layers, width 256). Each trains for 1,000 steps at length 16,384, batch 8, microbatch 2, four accumulation steps; 131.072M additional positions. Same streams, targets and schedule as the existing 16k K+a_proj/full controls. Fresh Adam, 40-step warmup and cosine decay. K peak LR 3e-5; new log-decay scalars peak LR 3e-3, with the same schedule multiplier. Scalar LR is a new choice, not tuned; negative results do not establish optimal attainable performance.

A shared trainable offset s to A_log implements alpha_new = alpha_old ** exp(s) at fixed layer input. Global arms use one scalar across all layers and heads; per-head arm uses 16 scalars. Original a_proj, A_log and dt_bias are frozen. K changes can still change downstream gate inputs. Multipliers below one slow scalar forgetting; delta-rule overwriting remains. All-position noisy-target MSE and gradient norm clipping at 1 are unchanged.

Evaluation uses the existing paired 2,048-series cohort (seed 93040003), repeatedly inspected during development. Validation uses a separate 512-series cohort. Curves show individual seeds and their mean; paired bootstrap intervals resample series within each seed and do not quantify training-seed uncertainty. Separately trained Transformer and 4k GDN controls have different total training data budgets. Checkpoint hashes, frozen tensors and training-data hashes are verified. Initial predictions were compared and small execution differences are recorded in summary.json; they are not bitwise identical. New runs use A100 GPUs, including PCIe and SXM variants, while historical adaptation controls used H100. Across histories and seeds the starting-checkpoint MSE differs by less than 0.63%. This does not bound hardware effects on the subsequent optimization trajectory; small endpoint gaps are not isolated parameterization effects. The new scalar LR is also distinct. All GDN curves use seeds185/186/188; the Transformer reference uses185/186/187. No claims of equivalence are made from closeness of mean curves.
''')
 print(json.dumps({'64k':[{**r} for r in rows if r['history']==65536],'worker_hours':summary['worker_hours']},indent=2))
if __name__=='__main__':main()
