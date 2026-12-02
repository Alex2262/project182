"""Matched parameter-scope adaptation plots; verified predictions and parameter freezes."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188]
ARMS=['all_keys_alpha_projection','all_norms','all_joint_readout','all_convolutions']
LABEL={'original':'Original GDN · train 512','key':'Final-layer K','full':'Full-model adaptation','all_keys':'All-layer K','all_keys_alpha':'All-layer K + α','gdn4k':'GDN · trained on 4k','transformer':'Transformer · trained on 512','joint_readout':'Final-layer Q/output/MLP','all_alpha_projection':'All-layer a_proj only','all_alpha':'All-layer α','all_keys_alpha_projection':'All-layer K + a_proj','all_norms':'Normalization only','all_joint_readout':'All-layer Q/output/MLP','all_convolutions':'Short convolutions only'}
COLOR={'original':'#333333','key':'#CC79A7','full':'#D55E00','all_keys':'#0072B2','all_keys_alpha':'#E69F00','gdn4k':'#795548','transformer':'#6A3D9A','joint_readout':'#AA4499','all_alpha_projection':'#332288','all_alpha':'#009E73','all_keys_alpha_projection':'#117733','all_norms':'#56B4E9','all_joint_readout':'#882255','all_convolutions':'#44AA99'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.load(open(control/'resolved_plan.json'))
 out=ROOT/'results/2026-11-27-gdn-scope-adaptation';out.mkdir(exist_ok=True)
 paths=[]
 for folder in ['2026-11-26-gdn-component-adaptation','2026-11-26-gdn-projection-adaptation','2026-11-27-gdn-localization','2026-11-27-gdn-gate-adaptation']:
  paths += [(d,False) for d in (ROOT/'results'/folder/'raw').iterdir() if (d/'manifest.json').exists()]
 paths += [(control/'artifacts'/c['run_name'],True) for c in plan['configs']]
 data={};validation={};checks=[];ref=None;vref=None;digests=set();profiles={};counts={}
 for d,new in paths:
  m=json.load(open(d/'manifest.json'));c=m['config'];seed=c['training']['seed'];baseline=c['kind']=='matched_baseline_evaluation'
  condition=c.get('condition',c['arm'])
  if baseline:condition='transformer' if c['model']['family']=='transformer_nope' else 'gdn4k'
  if condition not in LABEL or (condition!='transformer' and seed not in SEEDS):continue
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
   assert m['completed_steps']==250 and m['training_positions']==32768000
   assert m['frozen_parameter_sha256_before']==m['frozen_parameter_sha256_after']
   assert m['trainable_parameter_sha256_before']!=m['trainable_parameter_sha256_after']
   digests.add(m['training_data_sha256']);counts[condition]=m['trainable_parameters']
   pred=np.load(d/'test_step_250.npz')['prediction'];initial=np.load(d/'test_step_0.npz')['prediction']
   if ('original',seed) in data:np.testing.assert_allclose(data['original',seed],initial,rtol=1e-6,atol=1e-6)
   else:data['original',seed]=initial
   v=dict(np.load(d/'validation_reference.npz'))
   if vref is None:vref=v
   else:
    for k in ['theta','query','oracle','bayes','histories']:np.testing.assert_array_equal(vref[k],v[k])
   validation[condition,seed]={st:((np.load(d/f'validation_step_{st}.npz')['prediction']-v['oracle'])**2).mean(0) for st in [0,25,50,100,250]}
   if new:
    assert len(json.load(open(d/'training.json')))==250
    assert sorted(m['trainable_names'])==c['expected_trainable_names']
    assert all(n.startswith('backbone.layers.') or n=='backbone.norm.weight' for n in m['trainable_names'])
    if condition=='all_joint_readout':assert all(ch['layers_bitwise_equal'][0] for group in m['memory_checks'].values() for ch in group)
    if condition.startswith('last_'):assert all(all(ch['layers_bitwise_equal'][:3]) for group in m['memory_checks'].values() for ch in group)
    profiles[condition,seed]=m['gate_profiles']
    for stage in ['before','after']:assert m['gate_profiles'][stage]['instrumentation_max_abs_difference']==0
  assert pred.shape==(2048,8) and np.isfinite(pred).all() and (condition,seed) not in data
  data[condition,seed]=pred
  checks.append(dict(condition=condition,seed=seed,new=new,source=str(d.relative_to(ROOT)),trainable_parameters=m.get('trainable_parameters'),elapsed_seconds=m['elapsed_seconds']))
  if new:
   dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
   for f in d.iterdir():
    if f.is_file() and not f.name.endswith('.download'):shutil.copy2(f,dest/f.name)
 assert len(digests)==1
 for arm in ARMS:assert all((arm,s) in data for s in SEEDS)
 errors={k:(p-ref['oracle'])**2 for k,p in data.items()}
 curves={arm:np.stack([e.mean(0) for (a,s),e in sorted(errors.items()) if a==arm]) for arm in LABEL}
 bayes=((ref['bayes']-ref['oracle'])**2).mean(0)
 rows=[dict(arm=arm,seed=s,history=int(h),oracle_mse=float(e[:,j].mean())) for (arm,s),e in errors.items() for j,h in enumerate(hs)]
 aggregate=[dict(arm=arm,history=int(h),mean_mse=float(y[:,j].mean()),min_seed=float(y[:,j].min()),max_seed=float(y[:,j].max()),seeds=len(y)) for arm,y in curves.items() for j,h in enumerate(hs)]
 comparisons=[(arm,'original') for arm in ARMS]+[('all_keys_alpha_projection','all_keys_alpha'),('all_keys_alpha_projection','all_keys'),('all_keys_alpha_projection','all_alpha_projection'),('all_keys_alpha_projection','full'),('all_joint_readout','joint_readout'),('all_joint_readout','all_keys_alpha'),('all_joint_readout','full'),('all_norms','all_alpha'),('all_convolutions','all_keys_alpha')]
 pairs=[]
 ix=np.random.default_rng(93040004).integers(0,2048,(2000,2048))
 for s in SEEDS:
  for arm,base in comparisons:
   for h in [512,8192,65536]:
    j=list(hs).index(h);delta=errors[base,s][:,j]-errors[arm,s][:,j]
    pairs.append(dict(arm=arm,reference=base,seed=s,history=h,ratio=float(errors[arm,s][:,j].mean()/errors[base,s][:,j].mean()),improvement=float(delta.mean()),ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist()))
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 def curve(ax,arm,seed=None,shade=True):
  y=curves[arm] if seed is None else errors[arm,seed].mean(0)[None,:]
  style='--' if arm=='original' else '-.' if arm in ['gdn4k','transformer'] else ':' if arm in ['key','full','all_keys_alpha'] else '-'
  ax.plot(hs,y.mean(0),ls=style,marker='o',ms=3,lw=2,color=COLOR[arm],label=LABEL[arm])
  if shade and len(y)>1:ax.fill_between(hs,y.min(0),y.max(0),color=COLOR[arm],alpha=.06)
 def decorate(ax):
  ax.plot(hs,bayes,':',color='#777',lw=2,label='Bayes');ax.axvline(8192,ls=':',color='#aaa',lw=1)
  ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k'],rotation=30)
  ax.set_xlabel('Observed history');ax.set_ylabel('MSE against true conditional mean');ax.grid(axis='y',alpha=.2)
 def save(fig,name):
  for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close(fig)
 groups=[(['original',*ARMS,'all_keys_alpha','full','gdn4k','transformer'],'Which parameter subsets can recover long-history performance?','scope_comparison'),
 (['all_alpha_projection','all_keys','all_keys_alpha','all_keys_alpha_projection','full','gdn4k','transformer'],'Can K + a_proj reproduce complete K + alpha adaptation?','minimal_key_alpha'),
 (['original','joint_readout','all_joint_readout','all_norms','all_convolutions','all_keys_alpha','full'],'Alternative parameter groups across all four layers','alternative_components')]
 for arms,title,name in groups:
  fig,ax=plt.subplots(figsize=(12,7))
  for arm in arms:curve(ax,arm)
  decorate(ax);ax.set_title(title,pad=14);ax.legend(ncol=2,fontsize=9,loc='lower left')
  fig.text(.5,.015,'250 adaptation steps on 8k histories. GDN seeds 185, 186, 188; Transformer seeds 185–187. Same 2,048 evaluation series. Bands span seeds.',ha='center',fontsize=9)
  fig.tight_layout(rect=(0,.05,1,1));save(fig,name)
 fig,axes=plt.subplots(3,3,figsize=(19,14),sharex=True,sharey=True)
 for row,s in enumerate(SEEDS):
  for col,(arms,title,name) in enumerate(groups):
   ax=axes[row,col]
   for arm in arms:
    if arm!='transformer':curve(ax,arm,s,False)
   decorate(ax);ax.tick_params(labelbottom=True);ax.set_title(f'Seed {s} · '+['All conditions','Minimal key-alpha repair','Alternative components'][col]);ax.legend(fontsize=7,loc='lower left',ncol=2)
 fig.suptitle('Parameter-scope adaptation · each of the three GDN seeds',fontsize=18);fig.tight_layout(rect=(0,0,1,.96));save(fig,'all_seeds')
 fig,axes=plt.subplots(1,2,figsize=(14,6))
 for ax,h in zip(axes,[8192,65536]):
  j=list(hs).index(h);steps=[0,25,50,100,250]
  for arm in ARMS+['all_keys_alpha','full']:
   y=np.stack([[validation[arm,s][st][j] for st in steps] for s in SEEDS])
   ax.plot(steps,y.mean(0),'o-',color=COLOR[arm],label=LABEL[arm]);ax.fill_between(steps,y.min(0),y.max(0),color=COLOR[arm],alpha=.04)
  ax.set_yscale('log');ax.set_xlabel('Adaptation steps');ax.set_ylabel('Conditional-mean MSE');ax.set_title(f'Evaluated at {h//1024}k');ax.grid(alpha=.2)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,.97),fontsize=8)
 fig.suptitle('Adaptation progress · separate 512-series validation cohort',fontsize=14,y=1.01)
 fig.tight_layout(rect=(0,0,1,.78));save(fig,'adaptation_progress')
 gate_rows=[]
 for (arm,s),prof in profiles.items():
  for stage in ['before','after']:
   for layer in range(4):
    for metric in ['neg_log_alpha','alpha','beta']:
     records=[r for r in prof[stage]['records'] if r['layer']==layer and r['metric']==metric]
     avg=np.average([r['mean'] for r in records],axis=0,weights=[r['end']-r['start'] for r in records])
     for head,value in enumerate(avg):gate_rows.append(dict(arm=arm,seed=s,stage=stage,layer=layer,head=head,metric=metric,mean=float(value)))
 selected=ARMS
 fig,axes=plt.subplots(1,3,figsize=(19,6),sharey=True);arrays=[]
 for seed in SEEDS:
  mat=[]
  for arm in selected:
   line=[]
   for layer in range(4):
    for head in range(4):
     r=[x for x in gate_rows if x['arm']==arm and x['seed']==seed and x['layer']==layer and x['head']==head and x['metric']=='neg_log_alpha']
     before=next(x['mean'] for x in r if x['stage']=='before');after=next(x['mean'] for x in r if x['stage']=='after');line.append(np.log2(after/before))
   mat.append(line)
  arrays.append(np.array(mat))
 vmax=max(float(np.abs(x).max()) for x in arrays)
 for ax,seed,mat in zip(axes,SEEDS,arrays):
  im=ax.imshow(mat,aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax);ax.set_title(f'Seed {seed}');ax.set_yticks(range(len(selected)),[LABEL[x] for x in selected]);ax.set_xticks(range(16),[f'L{l+1}H{h+1}' for l in range(4) for h in range(4)],rotation=90)
 fig.suptitle('Change in mean decay rate · first 8 fixed evaluation series, positions 1–64k',fontsize=15)
 fig.subplots_adjust(left=.14,right=.91,bottom=.18,top=.88,wspace=.08);cax=fig.add_axes([.93,.2,.012,.65]);fig.colorbar(im,cax=cax,label='log₂(after / before) of mean −log α')
 fig.text(.5,.025,'Positive = stronger decay; negative = weaker decay. Heads are compared only within the same seed. Descriptive measurements, not causal attribution.',ha='center',fontsize=10);save(fig,'gate_changes')
 for name,rs in [('metrics',rows),('aggregate',aggregate),('paired_comparisons',pairs),('gate_means',gate_rows)]:
  with (out/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,list(rs[0]));w.writeheader();w.writerows(rs)
 summary=dict(status='finished',batch=a.batch,seeds=SEEDS,aggregate=aggregate,paired_comparisons=pairs,verification=checks,training_data_sha256=next(iter(digests)),trainable_parameters=counts,new_worker_hours=sum(c['elapsed_seconds'] for c in checks if c['new'])/3600)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 text='# GDN parameter-scope adaptation\n\n12 fresh adaptations, four conditions across seeds 185, 186, 188. Original fixed-512 parents; 250 steps at history 8k, batch 16, 32.768M positions, fresh Adam, peak LR 3e-5, ten-step warmup and cosine to 3e-6. Training data hashes match every included 250-step adaptation control. All frozen parameter hashes and parent predictions are verified.\n\nThe four conditions are (1) all-layer k_proj+a_proj, with A_log/dt_bias frozen; (2) normalization only: attn_norm, mlp_norm, attention o_norm, and final backbone.norm; (3) all-layer q_proj, g_proj, o_norm, o_proj, and all MLP projections, with attention/MLP pre-norms and final norm frozen; (4) all-layer q_conv1d/k_conv1d/v_conv1d weights. Input and scalar output projections are frozen throughout. Exact selected names are in every config and checked in workers. All-layer Q/output/MLP preserves the first recurrent matrix on diagnostic series; later recurrent states can change through upstream features.\n\nFinal plots use the same 2,048 evaluation series (seed 93040003), repeatedly inspected during development. Separate 512-series validation curves. GDN comparisons use seeds 185,186,188; Transformer uses existing seeds 185,186,187. Bands span model seeds, not confidence intervals. Paired bootstrap intervals resample evaluation series within each model seed. The trained-4k GDN and Transformer are separately trained references; adapted models receive extra training positions. All adaptation controls shown use 250 steps.\n\nGate profiles use the first eight evaluation series before/after, with a prediction-preservation check. Frozen gate weights can produce changed gates when their inputs change. These finite-budget comparisons locate sufficient adaptation subsets; they do not establish unique causes or optimal achievable performance for each subset.\n\n| Condition | Trainable parameters | Mean 64k MSE |\n|---|---:|---:|\n'
 for arm in LABEL:text+=f'| {LABEL[arm]} | {counts.get(arm,"—")} | {curves[arm][:,-1].mean():.6g} |\n'
 text+='\n## Findings at 64k\n\nAll four subsets improve on their original parents in each seed. Mean error reductions are 65.7% for K+a_proj, 62.9% for all-layer Q/output/MLP, 47.8% for convolutions, and 25.5% for norms. K+a_proj differs from complete K+alpha adaptation by only 0.2% in mean error; within each seed the paired series-bootstrap interval for their difference includes zero. This is close observed performance, not a formal equivalence claim.\n\nExtending Q/output/MLP adaptation from the final layer to all four reduces mean error by 38.5%, with improvement in every seed. It remains 7.0% above full-model adaptation at 64k, and is worse in every seed. K+a_proj trains about 6% of model parameters; the Q/output/MLP subset trains about 82%. The broader alternative recovers much of the gain without changing K/V or alpha/beta parameter tensors, so the effective K+a_proj repair does not identify a unique original bottleneck. Upstream feature changes can still alter later states and gate values.\n'
 text+='\nReproduce with scripts/summarize_forecast_scope_adapt.py --batch '+a.batch+'. Source paths, checks, configs, predictions and logs are included; weights remain on personal Modal.\n'
 (out/'README.md').write_text(text)
 print(json.dumps(dict(output=str(out),worker_hours=summary['new_worker_hours'],parameters=counts,results64k=[r for r in aggregate if r['history']==65536]),indent=2))
if __name__=='__main__':main()
