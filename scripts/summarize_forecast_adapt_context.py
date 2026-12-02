"""Iso-token adaptation-context sweep with paired prediction verification."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188];LENGTHS=[4096,8192,16384];TYPES=['full','key_alpha']
ARMS=[f'{a}_l{l}' for a in TYPES for l in LENGTHS]
LABEL={'original':'Original GDN · trained 512','gdn4k':'GDN · trained 4k','transformer':'Transformer · trained 512',
 'full_8k_250':'Full · previous 250-step schedule','key_alpha_8k_250':'K+a_proj · previous 250-step schedule',
 'full_8k_continued_1000':'Full · previous 250 + 750 continuation'}
LABEL.update({f'{a}_l{l}':('Full' if a=='full' else 'K+a_proj')+f' · adapt {l//1024}k' for a in TYPES for l in LENGTHS})
LENGTH_COLOR={4096:'#0072B2',8192:'#D55E00',16384:'#009E73'}
COLOR={'original':'#999999','gdn4k':'#7A3E9D','transformer':'#222222','full_8k_250':'#D55E00','key_alpha_8k_250':'#E69F00','full_8k_continued_1000':'#CC79A7'}
COLOR.update({f'{a}_l{l}':LENGTH_COLOR[l] for a in TYPES for l in LENGTHS})

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);args=ap.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/args.batch;plan=json.loads((control/'resolved_plan.json').read_text())
 out=ROOT/'results/2026-11-27-gdn-adaptation-context';out.mkdir(exist_ok=True)
 paths=[]
 for folder in ['2026-11-26-gdn-component-adaptation','2026-11-26-gdn-projection-adaptation','2026-11-27-gdn-localization','2026-11-27-gdn-scope-adaptation']:
  paths.extend((d,False) for d in (ROOT/'results'/folder/'raw').iterdir() if (d/'manifest.json').exists())
 paths.extend((control/'artifacts'/c['run_name'],True) for c in plan['configs'])
 data={};val={};checks=[];ref=None;vref=None;digests={l:set() for l in LENGTHS};schedules=[]
 for d,new in paths:
  m=json.loads((d/'manifest.json').read_text());c=m['config'];seed=c['training']['seed'];baseline=c['kind']=='matched_baseline_evaluation'
  if new:condition=c['condition']
  elif baseline:condition='transformer' if c['model']['family']=='transformer_nope' else 'gdn4k'
  elif c.get('condition')=='full_extended':condition='full_8k_continued_1000'
  elif c['arm']=='full' and c['adaptation']['steps']==250:condition='full_8k_250'
  elif c['arm']=='all_keys_alpha_projection' and c['adaptation']['steps']==250:condition='key_alpha_8k_250'
  else:continue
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
   pred=np.load(d/f'test_step_{end}.npz')['prediction'];initial=np.load(d/f'test_step_{start}.npz')['prediction']
   if not start:
    if ('original',seed) in data:np.testing.assert_allclose(data['original',seed],initial,rtol=1e-6,atol=1e-6)
    else:data['original',seed]=initial
   else:np.testing.assert_allclose(data['full_8k_250',seed],initial,rtol=1e-6,atol=1e-6)
   v=dict(np.load(d/'validation_reference.npz'))
   if vref is None:vref=v
   else:
    for k in ['theta','query','oracle','bayes','histories']:np.testing.assert_array_equal(vref[k],v[k])
   val[condition,seed]={st:((np.load(d/f'validation_step_{st}.npz')['prediction']-v['oracle'])**2).mean(0) for st in [start]+c['adaptation']['checkpoint_steps']}
   if new:
    tr=c['adaptation'];assert end==1000 and not start and m['fresh_optimizer'] and not m['optimizer_restored']
    assert tr['batch_size']*tr['length']==131072 and tr['microbatch_size']*tr['length']==32768
    assert tr['batch_size']//tr['microbatch_size']==4 and tr['warmup_positions']==40*131072
    assert m['newly_trained_positions']==131072000 and m['series_consumed']==1000*tr['batch_size']
    assert sorted(m['trainable_names'])==c['expected_trainable_names']
    digests[tr['length']].add(m['training_data_sha256'])
    logs=json.loads((d/'training.json').read_text());assert [x['step'] for x in logs]==list(range(1,1001))
    assert np.isfinite([x['loss'] for x in logs]).all()
    lrs=np.array([x['learning_rate'] for x in logs]);assert np.isclose(lrs[0],3e-6) and np.isclose(lrs[40],3e-5) and np.isclose(lrs[-1],3e-6)
    if schedules:np.testing.assert_array_equal(schedules[0],lrs)
    else:schedules.append(lrs)
    for stage in ['before','after']:assert m['gate_profiles'][stage]['instrumentation_max_abs_difference']==0
  assert pred.shape==(2048,8) and np.isfinite(pred).all() and (condition,seed) not in data
  data[condition,seed]=pred
  checks.append(dict(condition=condition,seed=seed,new=new,source=str(d.relative_to(ROOT)),trainable_parameters=m.get('trainable_parameters'),elapsed_seconds=m['elapsed_seconds']))
  if new:
   dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
   for f in d.iterdir():
    if f.is_file() and not f.name.endswith('.download'):shutil.copy2(f,dest/f.name)
 for l,ds in digests.items():assert len(ds)==1,(l,ds)
 for arm in ARMS:assert all((arm,s) in data for s in SEEDS)
 errors={k:(p-ref['oracle'])**2 for k,p in data.items()}
 curves={arm:np.stack([e.mean(0) for (a,s),e in sorted(errors.items()) if a==arm]) for arm in LABEL}
 bayes=((ref['bayes']-ref['oracle'])**2).mean(0)
 metrics=[dict(condition=arm,seed=s,history=int(h),oracle_mse=float(e[:,j].mean())) for (arm,s),e in errors.items() for j,h in enumerate(hs)]
 aggregate=[dict(condition=arm,history=int(h),mean_mse=float(y[:,j].mean()),min_seed=float(y[:,j].min()),max_seed=float(y[:,j].max()),seeds=len(y)) for arm,y in curves.items() for j,h in enumerate(hs)]
 comparisons=[(f'key_alpha_l{l}',f'full_l{l}') for l in LENGTHS]
 comparisons += [(f'{a}_l{big}',f'{a}_l{small}') for a in TYPES for big,small in [(8192,4096),(16384,8192),(16384,4096)]]
 comparisons += [(arm,'gdn4k') for arm in ARMS]+[(arm,'original') for arm in ARMS]
 comparisons += [('full_l8192','full_8k_continued_1000')]
 pairs=[];ix=np.random.default_rng(93040004).integers(0,2048,(2000,2048))
 for seed in SEEDS:
  for arm,base in comparisons:
   for h in [512,4096,8192,16384,65536]:
    j=list(hs).index(h);delta=errors[base,seed][:,j]-errors[arm,seed][:,j]
    pairs.append(dict(condition=arm,reference=base,seed=seed,history=h,ratio=float(errors[arm,seed][:,j].mean()/errors[base,seed][:,j].mean()),improvement=float(delta.mean()),ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist()))
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 def curve(ax,arm,seed=None,shade=True,label=None,style=None):
  y=curves[arm] if seed is None else errors[arm,seed].mean(0)[None,:]
  ls=style or ('--' if arm.startswith('key_alpha_l') or arm=='original' else '-.' if arm in ['gdn4k','transformer'] else '-')
  ax.plot(hs,y.mean(0),ls=ls,marker='o',ms=3,lw=2,color=COLOR[arm],label=label or LABEL[arm])
  if shade and len(y)>1:ax.fill_between(hs,y.min(0),y.max(0),color=COLOR[arm],alpha=.07)
 def decorate(ax):
  ax.plot(hs,bayes,':',color='#777',lw=1.8,label='Bayes');ax.set_xscale('log',base=2);ax.set_yscale('log')
  ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k'],rotation=30)
  ax.set_xlabel('Observed history');ax.set_ylabel('MSE against true conditional mean');ax.grid(axis='y',alpha=.2)
 def save(fig,name):
  for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close(fig)
 footer='1,000 steps / 131.072M added positions per adaptation. GDN seeds 185, 186, 188; Transformer seeds 185–187. Same 2,048 evaluation series; bands span seeds.'
 fig,axes=plt.subplots(1,2,figsize=(16,7),sharey=True)
 for ax,a in zip(axes,TYPES):
  for l in LENGTHS:curve(ax,f'{a}_l{l}',label=f'Fine-tune on {l//1024}k',style='-')
  for b in ['original','gdn4k','transformer']:curve(ax,b)
  decorate(ax);ax.set_title('Full-model fine-tuning' if a=='full' else 'All-layer K + a_proj fine-tuning');ax.legend(fontsize=9,loc='lower left',ncol=2)
 fig.suptitle('Does adaptation context matter at a matched data and step budget?',fontsize=16)
 fig.text(.5,.015,footer,ha='center',fontsize=9);fig.tight_layout(rect=(0,.055,1,.94));save(fig,'history_by_context')
 fig,axes=plt.subplots(1,3,figsize=(19,6.5),sharey=True)
 for ax,l in zip(axes,LENGTHS):
  for a in TYPES:curve(ax,f'{a}_l{l}',label='Full model' if a=='full' else 'K + a_proj')
  for b in ['gdn4k','transformer']:curve(ax,b)
  decorate(ax);ax.axvline(l,ls=':',color='#aaa',lw=1);ax.set_title(f'Fine-tune on {l//1024}k');ax.legend(fontsize=9,loc='lower left')
 fig.suptitle('Full versus restricted fine-tuning · 1,000 steps each',fontsize=16)
 fig.text(.5,.015,footer,ha='center',fontsize=9);fig.tight_layout(rect=(0,.055,1,.94));save(fig,'matched_methods')
 fig,axes=plt.subplots(3,2,figsize=(15,16),sharex=True,sharey=True)
 for row,seed in enumerate(SEEDS):
  for col,a in enumerate(TYPES):
   ax=axes[row,col]
   for l in LENGTHS:curve(ax,f'{a}_l{l}',seed,False,label=f'Adapt {l//1024}k',style='-')
   for b in ['original','gdn4k']:curve(ax,b,seed,False)
   curve(ax,'transformer',label='Transformer · 3-seed mean',shade=False)
   decorate(ax);ax.tick_params(labelbottom=True);ax.set_title(f'Seed {seed} · '+('Full model' if a=='full' else 'K + a_proj'));ax.legend(fontsize=8,ncol=2,loc='lower left')
 fig.suptitle('Each parent seed · same evaluation series and adaptation budget',fontsize=17);fig.tight_layout(rect=(0,0,1,.965));save(fig,'all_seeds')
 fig,axes=plt.subplots(2,3,figsize=(18,10),sharex=True,sharey='col');steps=[0,25,50,100,250,500,1000]
 for row,a in enumerate(TYPES):
  for col,h in enumerate([4096,16384,65536]):
   ax=axes[row,col];j=list(hs).index(h)
   for l in LENGTHS:
    condition=f'{a}_l{l}';y=np.stack([[val[condition,seed][st][j] for st in steps] for seed in SEEDS])
    ax.plot(steps,y.mean(0),'o-',color=LENGTH_COLOR[l],label=f'Adapt {l//1024}k');ax.fill_between(steps,y.min(0),y.max(0),color=LENGTH_COLOR[l],alpha=.08)
   ax.set_yscale('log');ax.set_xlabel('Adaptation steps');ax.set_ylabel('Conditional-mean MSE');ax.set_title(('Full model' if a=='full' else 'K + a_proj')+f' · evaluated at {h//1024}k');ax.grid(alpha=.2);ax.legend(fontsize=9)
 fig.suptitle('Learning curves · separate 512-series validation cohort',fontsize=17);fig.tight_layout(rect=(0,0,1,.95));save(fig,'adaptation_progress')
 fig,axes=plt.subplots(1,2,figsize=(14,6),sharey=True)
 for ax,a in zip(axes,TYPES):
  base='full_8k_250' if a=='full' else 'key_alpha_8k_250'
  curve(ax,base,style=':');curve(ax,f'{a}_l8192',label='Fresh 1,000-step schedule',style='-')
  if a=='full':curve(ax,'full_8k_continued_1000',style='--')
  for b in ['gdn4k','transformer']:curve(ax,b)
  decorate(ax);ax.set_title('Full model · 8k adaptation' if a=='full' else 'K + a_proj · 8k adaptation');ax.legend(fontsize=8,loc='lower left')
 fig.suptitle('Historical schedule comparisons · training budgets and schedules differ',fontsize=15)
 fig.text(.5,.01,'The 250-step endpoint saw 32.768M added positions; both 1,000-step endpoints saw 131.072M. These comparisons change the LR trajectory.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.04,1,.94));save(fig,'historical_8k')
 for name,rows in [('metrics',metrics),('aggregate',aggregate),('paired_comparisons',pairs)]:
  with (out/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 summary=dict(status='finished',batch=args.batch,seeds=SEEDS,aggregate=aggregate,paired_comparisons=pairs,verification=checks,
    training_data_sha256_by_context={str(k):next(iter(v)) for k,v in digests.items()},new_worker_hours=sum(x['elapsed_seconds'] for x in checks if x['new'])/3600)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 text='# Iso-token GDN adaptation context sweep\n\n18 fresh runs: full-model and all-layer K+a_proj adaptation, each at 4k/8k/16k contexts, seeds 185/186/188. Original fixed-512 4x256 parents; fresh Adam. Exactly 1,000 steps, 131,072 positions per step and 131.072M new positions in every run. Batches 32/16/8; microbatches 8/4/2; four accumulation steps. Peak LR 3e-5; 40-step linear warmup from 3e-6 and cosine to 3e-6. All-position noisy next-observation MSE. Validation checkpoints 25/50/100/250/500/1000.\n\nOnly k_proj and a_proj in all four layers are trainable in restricted runs; A_log, dt_bias, beta, all other backbone parameters, input projection and scalar readout are frozen. Full runs train everything. Parameter selectors, frozen hashes, initial predictions and data hashes are verified. Training streams are identical between full and restricted runs within each context; different contexts use different numbers of independent series, so the observation arrays are not identical across contexts. The common sampler preserves prefixes for a given series. Batch-8 support was checked against concatenated batch-16 draws across a sampler block boundary.\n\nEvaluation uses the same repeatedly inspected 2,048 series (seed 93040003) at 512 through 64k. Learning curves use separate 512-series validation data (seed 93040001). GDN comparisons use seeds 185/186/188; Transformer retains existing seeds 185/186/187. Bands span training seeds; paired bootstrap intervals resample series within each seed and do not represent training-seed uncertainty. The 4k-trained GDN and Transformer are separately trained references with 327.68M base positions; adapted GDNs receive another 131.072M positions.\n\nHistorical 8k controls are shown separately because their schedules and/or added data budgets differ. The old 1,000-step full-model continuation used a 250-step schedule followed by 750 steps at LR 3e-6. New runs have a fresh 1,000-step schedule; even their step-250 checkpoint is not the same intervention as an old 250-step run. These are finite-budget comparisons, not statements about the best possible optimization of each subset.\n\n| Condition | Mean 64k MSE |\n|---|---:|\n'
 for arm in LABEL:text+=f'| {LABEL[arm]} | {curves[arm][:,-1].mean():.6g} |\n'
 text+='\nReproduce with scripts/summarize_forecast_adapt_context.py --batch '+args.batch+'. Raw predictions, logs, manifests, source snapshots and resolved configs are included; model checkpoints remain on personal Modal.\n'
 (out/'README.md').write_text(text)
 print(json.dumps(dict(output=str(out),worker_hours=summary['new_worker_hours'],results=[r for r in aggregate if r['history'] in [4096,8192,16384,65536]]),indent=2))
if __name__=='__main__':main()
