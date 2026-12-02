"""Three-seed localization and continuation comparisons with artifact verification."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188]
ARMS=['all_keys','last_block','all_blocks','all_keys_alpha','all_keys_beta','all_keys_conv','key_extended','full_extended']
LABEL={'original':'Original GDN · train 512','key':'Final-layer K · 250 steps','full':'Full model · 250 steps','query_key_value':'Final-layer QKV · 250 steps','joint_readout':'Final-layer joint readout','all_keys':'All-layer K','last_block':'Entire final block','all_blocks':'All four blocks','all_keys_alpha':'All-layer K + alpha','all_keys_beta':'All-layer K + beta','all_keys_conv':'All-layer K + key convolutions','key_extended':'Final-layer K · 1,000 steps','full_extended':'Full model · 1,000 steps','gdn4k':'GDN · train 4k','transformer':'Transformer · train 512'}
COLOR={'original':'#222222','key':'#CC79A7','full':'#D55E00','query_key_value':'#117733','joint_readout':'#AA4499','all_keys':'#0072B2','last_block':'#009E73','all_blocks':'#882255','all_keys_alpha':'#E69F00','all_keys_beta':'#56B4E9','all_keys_conv':'#44AA99','key_extended':'#AA3377','full_extended':'#EE7733','gdn4k':'#795548','transformer':'#6A3D9A'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.load(open(control/'resolved_plan.json'))
 out=ROOT/'results/2026-11-27-gdn-localization';out.mkdir(exist_ok=True)
 prior=[ROOT/'results/2026-11-26-gdn-component-adaptation/raw',ROOT/'results/2026-11-26-gdn-projection-adaptation/raw']
 paths=[(d,False) for p in prior for d in p.iterdir() if (d/'manifest.json').exists()]
 paths +=[(control/'artifacts'/c['run_name'],True) for c in plan['configs']]
 data={};validation={};checks=[];ref=None;vref=None;digests={250:set(),1000:set()};rows=[]
 for d,new in paths:
  m=json.load(open(d/'manifest.json'));c=m['config'];seed=c['training']['seed'];baseline=c['kind']=='matched_baseline_evaluation'
  condition=c.get('condition',c['arm'])
  if baseline:condition='transformer' if c['model']['family']=='transformer_nope' else 'gdn4k'
  if condition not in LABEL:continue
  if condition!='transformer' and seed not in SEEDS:continue
  assert m['status']=='finished'
  r=dict(np.load(d/'test_reference.npz'))
  if ref is None:ref=r
  else:
   for k in ['theta','query','oracle','bayes','histories']:np.testing.assert_array_equal(ref[k],r[k])
  hs=r['histories']
  if baseline:
   assert m['completed_series']==2048 and m['model_sha256_before']==m['model_sha256_after']
   pred=np.load(d/'test_predictions.npz')['prediction']
  else:
   start=c.get('resume_adaptation_step',0);end=c['adaptation']['steps']
   assert m['completed_steps']==end and m['training_positions']==end*131072
   assert m['frozen_parameter_sha256_before']==m['frozen_parameter_sha256_after']
   assert m['trainable_parameter_sha256_before']!=m['trainable_parameter_sha256_after']
   digests[end].add(m['training_data_sha256'])
   pred=np.load(d/f'test_step_{end}.npz')['prediction'];initial=np.load(d/f'test_step_{start}.npz')['prediction']
   if not start:
    if ('original',seed) in data:np.testing.assert_allclose(data['original',seed],initial,rtol=1e-6,atol=1e-6)
    else:data['original',seed]=initial
   else:
    np.testing.assert_allclose(data[c['arm'],seed],initial,rtol=1e-6,atol=1e-6)
    assert m['optimizer_restored'] and not m['fresh_optimizer']
    assert m['verified_consumed_prefix_sha256']==c['resume_training_data_sha256']
    assert m['newly_trained_positions']==98304000
   v=dict(np.load(d/'validation_reference.npz'))
   if vref is None:vref=v
   else:
    for k in ['theta','query','oracle','bayes','histories']:np.testing.assert_array_equal(vref[k],v[k])
   steps=[start]+c['adaptation']['checkpoint_steps']
   validation[condition,seed]={s:((np.load(d/f'validation_step_{s}.npz')['prediction']-v['oracle'])**2).mean(0) for s in steps}
   if new:
    log=json.load(open(d/'training.json'));assert len(log)==end-start
    if start:assert all(row['learning_rate']==3e-6 for row in log)
    assert all(n.startswith('backbone.layers.') for n in m['trainable_names']) if condition not in ['full_extended'] else True
    if condition in ['last_block','key_extended']:
     assert all(all(ch['layers_bitwise_equal'][:3]) for group in m['memory_checks'].values() for ch in group)
  assert pred.shape==(2048,8) and np.isfinite(pred).all();assert (condition,seed) not in data
  data[condition,seed]=pred
  checks.append(dict(condition=condition,seed=seed,new=new,source=str(d.relative_to(ROOT)),trainable_parameters=m.get('trainable_parameters'),elapsed_seconds=m['elapsed_seconds'],optimizer_restored=m.get('optimizer_restored'),frozen_parameters_verified=True))
  if new:
   dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
   for f in d.iterdir():
    if f.is_file() and not f.name.endswith('.download'):shutil.copy2(f,dest/f.name)
 assert all(len(x)==1 for x in digests.values())
 for arm in ARMS:assert all((arm,s) in data for s in SEEDS)
 errors={k:(p-ref['oracle'])**2 for k,p in data.items()}
 curves={arm:np.stack([e.mean(0) for (a,s),e in sorted(errors.items()) if a==arm]) for arm in LABEL}
 bayes=((ref['bayes']-ref['oracle'])**2).mean(0)
 for (arm,s),e in errors.items():
  for j,h in enumerate(hs):rows.append(dict(arm=arm,seed=s,history=int(h),oracle_mse=float(e[:,j].mean())))
 aggregate=[dict(arm=arm,history=int(h),mean_mse=float(y[:,j].mean()),min_seed=float(y[:,j].min()),max_seed=float(y[:,j].max()),seeds=len(y)) for arm,y in curves.items() for j,h in enumerate(hs)]
 pairs=[]
 comparisons=[('all_keys','key'),('last_block','query_key_value'),('all_blocks','last_block'),('all_blocks','full'),('all_keys','all_blocks'),('all_keys_alpha','all_keys'),('all_keys_beta','all_keys'),('all_keys_conv','all_keys'),('key_extended','key'),('full_extended','full'),('full_extended','gdn4k')]
 for s in SEEDS:
  ix=np.random.default_rng(93040004).integers(0,2048,(2000,2048))
  for arm,base in comparisons:
   for h in [512,8192,65536]:
    j=list(hs).index(h);delta=errors[base,s][:,j]-errors[arm,s][:,j]
    pairs.append(dict(arm=arm,reference=base,seed=s,history=h,ratio=float(errors[arm,s][:,j].mean()/errors[base,s][:,j].mean()),improvement=float(delta.mean()),ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist()))
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 def curve(ax,arm,seed=None,shade=True):
  y=curves[arm] if seed is None else errors[arm,seed].mean(0)[None,:]
  style='--' if arm=='original' else '-.' if arm in ['gdn4k','transformer'] else ':' if arm in ['key','full'] else '-'
  ax.plot(hs,y.mean(0),ls=style,marker='o',ms=3,lw=2,color=COLOR[arm],label=LABEL[arm])
  if shade and len(y)>1:ax.fill_between(hs,y.min(0),y.max(0),color=COLOR[arm],alpha=.07)
 def decorate(ax):
  ax.plot(hs,bayes,':',color='#777',lw=2,label='Bayes');ax.axvline(8192,ls=':',color='#aaa',lw=1)
  ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k'],rotation=30)
  ax.set_xlabel('Observed history');ax.set_ylabel('MSE against true conditional mean');ax.grid(axis='y',alpha=.2)
 def save(fig,name):
  for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close(fig)
 groups=[(['original','key','all_keys','last_block','all_blocks','full','gdn4k','transformer'],'Where does adaptation help? · 250-step comparisons','layer_localization'),
 (['key','all_keys','all_keys_alpha','all_keys_beta','all_keys_conv','all_blocks','full'],'What needs to change alongside keys? · 250-step comparisons','key_combinations'),
 (['original','key','key_extended','full','full_extended','gdn4k','transformer'],'Does more adaptation close the remaining gap?','duration_history')]
 for arms,title,name in groups:
  fig,ax=plt.subplots(figsize=(12,7))
  for arm in arms:curve(ax,arm)
  decorate(ax);ax.set_title(title,pad=14);ax.legend(ncol=2,fontsize=9.5,loc='lower left')
  fig.text(.5,.015,'GDN means/ranges: seeds 185, 186, 188. Same 2,048 test series. Transformer uses existing seeds 185–187. Adaptation history = 8k.',ha='center',fontsize=9)
  fig.tight_layout(rect=(0,.05,1,1));save(fig,name)
 fig,axes=plt.subplots(1,2,figsize=(13,5.7))
 for ax,h in zip(axes,[8192,65536]):
  j=list(hs).index(h)
  for arm,base in [('key_extended','key'),('full_extended','full')]:
   steps=[0,25,50,100,250,500,1000];y=np.stack([[ (validation[base,s] if st<=250 else validation[arm,s])[st][j] for st in steps] for s in SEEDS])
   ax.plot(steps,y.mean(0),'o-',color=COLOR[arm],label=LABEL[arm]);ax.fill_between(steps,y.min(0),y.max(0),color=COLOR[arm],alpha=.08)
  ax.axvline(250,color='#777',ls='--',label='Resume at fixed LR 3e-6');ax.set_yscale('log');ax.set_xlabel('Total adaptation steps');ax.set_ylabel('Conditional-mean MSE');ax.set_title(f'Evaluated at {h//1024}k');ax.grid(alpha=.2);ax.legend(fontsize=9)
 fig.suptitle('Continued optimization · same optimizer state and uninterrupted data stream',fontsize=14)
 fig.text(.5,.01,'Three model seeds; shading spans seeds. Separate 512-series validation cohort.',ha='center',fontsize=10)
 fig.tight_layout(rect=(0,.045,1,.94));save(fig,'duration_progress')
 fig,axes=plt.subplots(1,2,figsize=(13,5.7))
 for ax,h in zip(axes,[8192,65536]):
  j=list(hs).index(h);steps=[0,25,50,100,250]
  for arm in ['all_keys','last_block','all_blocks','all_keys_alpha','all_keys_beta','all_keys_conv','full']:
   y=np.stack([[validation[arm,s][st][j] for st in steps] for s in SEEDS])
   ax.plot(steps,y.mean(0),'o-',color=COLOR[arm],label=LABEL[arm]);ax.fill_between(steps,y.min(0),y.max(0),color=COLOR[arm],alpha=.05)
  ax.set_yscale('log');ax.set_xlabel('Adaptation steps');ax.set_ylabel('Conditional-mean MSE');ax.set_title(f'Evaluated at {h//1024}k');ax.grid(alpha=.2)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.95),fontsize=9)
 fig.suptitle('Localization adaptation progress · separate 512-series validation cohort',fontsize=14,y=1.01)
 fig.tight_layout(rect=(0,0,1,.78));save(fig,'localization_progress')
 fig,axes=plt.subplots(3,3,figsize=(19,14),sharex=True,sharey=True)
 for row,s in enumerate(SEEDS):
  for col,(arms,title,name) in enumerate(groups):
   ax=axes[row,col]
   for arm in arms:
    if arm!='transformer':curve(ax,arm,s,False)
   decorate(ax);ax.tick_params(labelbottom=True);ax.set_title(f'Seed {s} · '+['Layer scope','Key combinations','Longer adaptation'][col]);ax.legend(fontsize=7,loc='lower left',ncol=2)
 fig.suptitle('Localization and duration · each of the three GDN seeds',fontsize=18);fig.tight_layout(rect=(0,0,1,.96));save(fig,'all_seeds')
 for name,rs in [('metrics',rows),('aggregate',aggregate),('paired_comparisons',pairs)]:
  with (out/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,list(rs[0]));w.writeheader();w.writerows(rs)
 summary=dict(status='finished',batch=a.batch,seeds=SEEDS,aggregate=aggregate,paired_comparisons=pairs,verification=checks,training_data_hashes={str(k):next(iter(v)) for k,v in digests.items()},new_worker_hours=sum(c['elapsed_seconds'] for c in checks if c['new'])/3600)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 text='# GDN localization and duration experiments\n\nAll new runs use seeds 185, 186, 188. Prior GDN comparisons have been recomputed over these same three seeds. The saved Transformer reference uses its existing seeds 185, 186, 187. All final curves use the same 2,048 test series, seed 93040003; the progress curves use the separate 512-series validation cohort. Bands span model seeds, not confidence intervals.\n\n18 fresh runs: all-layer K, final block, all four blocks, all-layer K+alpha, all-layer K+beta, and all-layer K+key-convolution weights. Each starts from its original 512-trained parent and uses the exact previous 250-step, 8k-history, 16-series batch, 4-microbatch accumulation, 32.768M-position adaptation recipe. Fresh Adam, peak LR 3e-5, ten-step warmup, cosine to 3e-6. In block adaptations the input projection, final normalization and scalar head remain frozen. Only named parameters are trainable; frozen hashes are checked. Alpha includes a_proj, A_log and dt_bias; beta includes b_proj. Gate outputs can still change when upstream features change, even if their generating weights are frozen.\n\nSix duration extensions resume the existing final-layer K-only and full-model adaptation endpoints at step 250, restore Adam state, verify and skip the consumed 4,000-series data prefix, and continue through total step 1,000 at fixed LR 3e-6. They add 98.304M positions per run; total adaptation exposure becomes 131.072M. No warmup or data restart. The resumed model predictions match the previous step-250 endpoints.\n\nParameter counts and optimization difficulty differ across arms. These are finite-budget comparisons, not proofs of unique bottlenecks. The duration comparison changes data/steps intentionally; a flat result is conditional on the low continuation learning rate. Paired bootstrap intervals resample test series within each trained seed and do not include training-seed uncertainty.\n\n## Mean 64k error\n\n| Condition | MSE |\n|---|---:|\n'
 for arm in ['original','key',*ARMS,'full','gdn4k','transformer']:text+=f'| {LABEL[arm]} | {curves[arm][:,-1].mean():.6g} |\n'
 text+='\nReproduce with scripts/summarize_forecast_localization.py --batch '+a.batch+'. Raw new predictions, manifests, logs and source snapshots are in raw/. Earlier sources are listed in summary.json. Checkpoints remain on personal Modal.\n'
 (out/'README.md').write_text(text)
 print(json.dumps(dict(output=str(out),worker_hours=summary['new_worker_hours'],results64k=[r for r in aggregate if r['history']==65536]),indent=2))
if __name__=='__main__':main()
