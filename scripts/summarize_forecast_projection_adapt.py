"""Joint analysis of projection adaptations and baselines on one matched test cohort."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188,189,190]
OLD=['query','memory_output','final_mlp','update_gates','full']
NEW=['key','value','query_key','query_value','key_value','query_key_value','joint_readout']
LABEL={'query':'Q only','key':'K only','value':'V only','query_key':'Q+K','query_value':'Q+V','key_value':'K+V','query_key_value':'Q+K+V','joint_readout':'Joint readout (Q + output + MLP)','full':'Full fine-tuning','memory_output':'Output processing','final_mlp':'Final MLP','update_gates':'Update gates','original':'Original GDN · train 512','transformer':'Transformer · train 512','gdn4k':'GDN · train 4k'}
COLOR={'query':'#0072B2','key':'#CC79A7','value':'#009E73','query_key':'#56B4E9','query_value':'#E69F00','key_value':'#882255','query_key_value':'#117733','joint_readout':'#AA4499','full':'#D55E00','memory_output':'#E69F00','final_mlp':'#009E73','update_gates':'#CC79A7','original':'#222222','transformer':'#6A3D9A','gdn4k':'#795548'}
STEPS=[0,25,50,100,250]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);args=ap.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/args.batch
 plan=json.loads((control/'resolved_plan.json').read_text());old=ROOT/'results/2026-11-26-gdn-component-adaptation'
 out=ROOT/'results/2026-11-26-gdn-projection-adaptation';out.mkdir(exist_ok=True)
 data={};val={};checks=[];ref=None;vref=None;hashes=set();rows=[]
 paths=[(d,False) for d in sorted((old/'raw').iterdir()) if (d/'manifest.json').exists()]
 paths += [(control/'artifacts'/c['run_name'],True) for c in plan['configs']]
 for d,isnew in paths:
  m=json.loads((d/'manifest.json').read_text());c=m['config'];assert m['status']=='finished'
  r=dict(np.load(d/'test_reference.npz'))
  if ref is None:ref=r
  else:
   for k in ['theta','query','bayes','oracle','histories']:np.testing.assert_array_equal(ref[k],r[k])
  seed=c['training']['seed'];hs=r['histories'];baseline=c['kind']=='matched_baseline_evaluation'
  if baseline:
   assert m['completed_series']==2048 and m['model_sha256_before']==m['model_sha256_after']
   arm='transformer' if c['model']['family']=='transformer_nope' else 'gdn4k'
   pred=np.load(d/'test_predictions.npz')['prediction']
  else:
   arm=c['arm'];assert m['completed_steps']==250 and m['training_positions']==32768000 and m['series_consumed']==4000
   assert m['frozen_parameter_sha256_before']==m['frozen_parameter_sha256_after']
   assert m['trainable_parameter_sha256_before']!=m['trainable_parameter_sha256_after']
   hashes.add(m['training_data_sha256'])
   pred=np.load(d/'test_step_250.npz')['prediction'];parent=np.load(d/'test_step_0.npz')['prediction']
   if ('original',seed) in data:np.testing.assert_allclose(data['original',seed],parent,rtol=1e-6,atol=1e-6)
   else:data['original',seed]=parent
   v=dict(np.load(d/'validation_reference.npz'))
   if vref is None:vref=v
   else:
    for k in ['theta','query','bayes','oracle','histories']:np.testing.assert_array_equal(vref[k],v[k])
   val[arm,seed]=np.array([((np.load(d/f'validation_step_{s}.npz')['prediction']-v['oracle'])**2).mean(0) for s in STEPS])
   assert set(m['memory_checks'])=={'25','50','100','250'}
   for batch in m['memory_checks'].values():
    for check in batch:
     if arm in ['query','memory_output','final_mlp','joint_readout']:assert all(check['layers_bitwise_equal'])
     elif arm!='full':assert all(check['layers_bitwise_equal'][:3])
  assert pred.shape==(2048,8) and np.isfinite(pred).all()
  assert (arm,seed) not in data;data[arm,seed]=pred
  checks.append(dict(arm=arm,seed=seed,new_job=isnew,elapsed_seconds=m['elapsed_seconds'],source=str(d.relative_to(ROOT)),trainable_parameters=m.get('trainable_parameters'),memory_checks=m.get('memory_checks'),test_cohort_sha256=m['test_cohort_sha256']))
  if isnew:
   dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
   for f in d.iterdir():
    if f.is_file() and not f.name.endswith('.download'):shutil.copy2(f,dest/f.name)
 assert len(hashes)==1
 for arm in OLD+NEW+['original','gdn4k']:assert sorted(s for a,s in data if a==arm)==SEEDS
 assert sorted(s for a,s in data if a=='transformer')==[185,186,187]
 errors={k:(p-ref['oracle'])**2 for k,p in data.items()}
 curves={arm:np.stack([errors[arm,s].mean(0) for a,s in sorted(data) if a==arm]) for arm in LABEL}
 bayes=((ref['bayes']-ref['oracle'])**2).mean(0)
 for (arm,seed),e in errors.items():
  for j,h in enumerate(hs):rows.append(dict(arm=arm,seed=seed,history=int(h),oracle_mse=float(e[:,j].mean()),bayes_distance=float(((data[arm,seed][:,j]-ref['bayes'][:,j])**2).mean())))
 aggregate=[dict(arm=a,history=int(h),mean_mse=float(y[:,j].mean()),min_seed=float(y[:,j].min()),max_seed=float(y[:,j].max()),seed_count=len(y),reduction_from_original=float(1-y[:,j].mean()/curves['original'][:,j].mean())) for a,y in curves.items() for j,h in enumerate(hs)]
 pairs=[]
 # Paired series resampling; these intervals condition on each trained checkpoint.
 for seed in SEEDS:
  ix=np.random.default_rng(93040004).integers(0,2048,(2000,2048))
  comparisons=[(a,'original') for a in NEW]+[('query_key_value','joint_readout'),('query_key_value','full'),('joint_readout','query'),('joint_readout','full'),('query_key_value','gdn4k')]
  for a,b in comparisons:
   for h in [512,8192,65536]:
    j=list(hs).index(h);delta=errors[b,seed][:,j]-errors[a,seed][:,j]
    ci=np.quantile(delta[ix].mean(1),[.025,.975])
    pairs.append(dict(adaptation=a,reference=b,seed=seed,history=h,mean_improvement=float(delta.mean()),ci95=ci.tolist(),ratio=float(errors[a,seed][:,j].mean()/errors[b,seed][:,j].mean())))
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 ticks=['512','1k','2k','4k','8k','16k','32k','64k']
 def draw(ax,arm,seed=None,shade=True):
  y=curves[arm] if seed is None else errors[arm,seed].mean(0)[None,:]
  style='--' if arm=='original' else '-.' if arm in ['transformer','gdn4k'] else '-'
  ax.plot(hs,y.mean(0),ls=style,marker=None if arm=='original' else 'o',ms=3,lw=2,color=COLOR[arm],label=LABEL[arm])
  if shade and len(y)>1:ax.fill_between(hs,y.min(0),y.max(0),color=COLOR[arm],alpha=.07)
 def decorate(ax):
  ax.plot(hs,bayes,':',color='#777777',lw=2,label='Bayes');ax.axvline(8192,color='#aaa',ls=':',lw=1)
  ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,ticks,rotation=30)
  ax.set_xlabel('Observed history at evaluation');ax.set_ylabel('MSE against true conditional mean');ax.grid(axis='y',alpha=.2)
 def save(fig,name):
  for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close(fig)
 def footer(fig):fig.text(.5,.012,'Same 2,048 test series. Five GDN seeds; three Transformer seeds. Shading spans model seeds. Adaptation history = 8k.',ha='center',fontsize=10)
 focused=['original','query','joint_readout','query_key_value','full','gdn4k','transformer']
 fig,ax=plt.subplots(figsize=(12,7))
 for a in focused:draw(ax,a)
 decorate(ax);ax.legend(ncol=2,fontsize=9.5,loc='lower left');ax.set_title('Can better use of existing memory match changes to memory formation?',pad=15)
 footer(fig);fig.tight_layout(rect=(0,.05,1,1));save(fig,'memory_vs_readout')
 fig,axes=plt.subplots(1,2,figsize=(16,7),sharey=True)
 for ax,arms,title in zip(axes,[['original','query','key','value','full','gdn4k','transformer'],['original','query_key','query_value','key_value','query_key_value','joint_readout','full']],['Individual projections','Joint adaptations']):
  for a in arms:draw(ax,a)
  decorate(ax);ax.set_title(title);ax.legend(loc='lower left',fontsize=9)
 fig.suptitle('Final-layer adaptations · 250 steps on 8k histories · identical added data',fontsize=16)
 footer(fig);fig.tight_layout(rect=(0,.055,1,.95));save(fig,'projection_comparisons')
 fig,axes=plt.subplots(2,3,figsize=(16,9),sharex=True,sharey=True)
 seedarms=['original','query','joint_readout','query_key_value','full','gdn4k']
 for ax,s in zip(axes.flat,SEEDS):
  for a in seedarms:draw(ax,a,seed=s,shade=False)
  decorate(ax);ax.tick_params(labelbottom=True);ax.set_title(f'Seed {s}')
 handles,labels=axes.flat[0].get_legend_handles_labels();axes.flat[-1].axis('off');axes.flat[-1].legend(handles,labels,loc='center',fontsize=11,frameon=False)
 fig.suptitle('Memory formation versus joint readout · individual GDN seeds',fontsize=17);footer(fig);fig.tight_layout(rect=(0,.05,1,.95));save(fig,'memory_vs_readout_all_seeds')
 fig,axes=plt.subplots(1,2,figsize=(13,5.6))
 for ax,h in zip(axes,[8192,65536]):
  j=list(hs).index(h)
  for a in ['query','key','value','query_key_value','joint_readout','full']:
   y=np.stack([val[a,s][:,j] for s in SEEDS]);ax.plot(STEPS,y.mean(0),'o-',color=COLOR[a],label=LABEL[a]);ax.fill_between(STEPS,y.min(0),y.max(0),color=COLOR[a],alpha=.06)
  ax.set_yscale('log');ax.set_xticks(STEPS);ax.set_xlabel('Adaptation steps');ax.set_ylabel('Conditional-mean MSE');ax.set_title(f'Evaluate at {h//1024}k');ax.grid(alpha=.2)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.95),fontsize=10)
 fig.suptitle('Adaptation progress on the separate 512-series validation cohort',fontsize=14,y=1.01)
 fig.tight_layout(rect=(0,0,1,.82));save(fig,'adaptation_progress')
 # Updated version of the originally requested overlay, now fully matched through 64k.
 fig,ax=plt.subplots(figsize=(12,7.5))
 for a in ['original',*OLD,'gdn4k','transformer']:draw(ax,a)
 decorate(ax);ax.legend(ncol=2,fontsize=9.5,loc='lower left');ax.set_title('Original component adaptations with matched Transformer and 4k GDN baselines',pad=15)
 footer(fig);fig.tight_layout(rect=(0,.05,1,1));save(fig,'previous_adaptations_matched_baselines')
 for name,records in [('metrics',rows),('aggregate',aggregate),('paired_comparisons',pairs)]:
  with (out/f'{name}.csv').open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 summary=dict(status='finished',batch=args.batch,previous_results=str(old.relative_to(ROOT)),aggregate=aggregate,paired_comparisons=pairs,checks=checks,shared_training_data_sha256=next(iter(hashes)),test_seed=93040003,test_series=2048,new_worker_hours=sum(r['elapsed_seconds'] for r in checks if r['new_job'])/3600)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 text='# Final-layer projection adaptation and matched baseline evaluations\n\n35 new adaptations: K, V, QK, QV, KV, QKV, and joint readout (Q + g_proj/o_norm/o_proj + MLP), each on seeds 185/186/188/189/190. Only the listed final-layer parameters change. Short-convolution weights, alpha/beta parameters, norms outside o_norm, scalar output head, and lower layers remain frozen. Every adaptation uses the same recipe and stream as the previous 25 runs: 250 steps, 16 x 8,192 positions per step, microbatch four with four accumulations, 32.768M added positions, fresh Adam, peak LR 3e-5, ten-step warmup, cosine decay to 3e-6.\n\nThree existing 512-trained Transformer seeds 185/186/187 and five 4k-trained GDN seeds are evaluated without weight changes. All final comparisons use identical 2,048 test series, seed 93040003, at histories 512 through 64k. The prior adaptation arms are reused from the previous results with exact reference-array and data-hash checks. Final endpoint is fixed step 250; validation curves use a distinct 512-series cohort.\n\nFrozen-parameter hashes are verified. The joint-readout recurrent matrices are bitwise unchanged on the diagnostic series at every logged checkpoint; the lower three recurrent layers remain unchanged for every new arm. Bootstrap intervals resample paired test series within seed; they do not quantify training-seed uncertainty. Plotted bands show seed ranges.\n\nThese comparisons identify sufficient repair locations under one adaptation schedule. Parameter counts and optimization difficulty differ between arms. There is no short-history continuation control, so benefits combine extra training and longer-history exposure.\n\n## Mean 64k error\n\n| Condition | MSE | Model seeds |\n|---|---:|---:|\n'
 for a in ['original','query',*NEW,'full','gdn4k','transformer']:
  y=curves[a][:,-1];text+=f'| {LABEL[a]} | {y.mean():.6g} | {len(y)} |\n'
 text+='\nReproduce with `scripts/summarize_forecast_projection_adapt.py --batch '+args.batch+'`. Raw new artifacts are in `raw/`; previous artifacts are referenced in `summary.json`. Weights remain on personal Modal.\n'
 (out/'README.md').write_text(text)
 print(json.dumps(dict(output=str(out),worker_hours=summary['new_worker_hours'],results64k=[r for r in aggregate if r['history']==65536]),indent=2))
if __name__=='__main__':main()
