"""Summarize conditional write survival, readout, branch comparisons and reversions."""
import argparse,json,csv,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[185,186,188];VAR=['original','adapted'];COL={'original':'#777777','adapted':'#0072B2'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.loads((control/'resolved_plan.json').read_text());out=ROOT/'results/2026-11-28-gdn-memory-diagnostics';out.mkdir(exist_ok=True)
 byseed={};allchecks=[];reference=None;hours=0
 for c in plan['configs']:
  d=control/'artifacts'/c['run_name'];m=json.loads((d/'manifest.json').read_text());assert m['status']=='finished' and m['completed_trace_series']==16
  assert m['parameter_sha256_before']==m['parameter_sha256_after'];hours+=m['elapsed_seconds']/3600
  r=dict(np.load(d/'reference.npz'))
  if reference is not None:
   for k in reference:np.testing.assert_array_equal(reference[k],r[k])
  reference=r
  data={k:json.loads((d/f'{k}.json').read_text()) for k in ['write_age','checks','geometry','gates','shared_inputs','metrics']}
  data['predictions']=dict(np.load(d/'predictions.npz'));byseed[c['seed']]=data;allchecks+=data['checks']
  dest=out/'raw'/d.name;shutil.copytree(d,dest,dirs_exist_ok=True)
 hs=reference['histories'];metrics=[]
 for seed,d in byseed.items():
  for condition,p in d['predictions'].items():
   assert p.shape==(512,8) and np.isfinite(p).all()
   for j,t in enumerate(hs):metrics.append(dict(seed=seed,condition=condition,history=int(t),mse=float(((p[:,j]-reference['oracle'][:,j])**2).mean())))
 # Combine heads by concatenation: sqrt(sum squared per-head norms), then divide within series.
 # These norm ratios are not additive shares of information or energy.
 grouped=[]
 for seed,d in byseed.items():
  for variant in VAR:
   for query in [16384,65536]:
    rows=[r for r in d['write_age'] if r['variant']==variant and r['query']==query]
    ages=sorted(set((r['age_low'],r['age_high']) for r in rows))
    for layer in range(4):
     for young,old in ages:
      for series in range(16):
       rs=[r for r in rows if r['layer']==layer and r['series']==series and r['age_low']==young];assert len(rs)==4
       norm=lambda key:np.sqrt(sum(r[key]**2 for r in rs))
       born=norm('birth_state_norm');surv=norm('surviving_state_norm');read=norm('readout_norm');state=norm('full_state_norm');totalread=norm('full_readout_norm')
       scalar=np.sqrt(sum((r['birth_state_norm']*np.exp(r['scalar_only_log_retention']))**2 for r in rs))
       grouped.append(dict(seed=seed,variant=variant,query=query,layer=layer,series=series,age_low=young,age_high=old,
        survival_ratio=surv/max(born,1e-30),scalar_only_survival=scalar/max(born,1e-30),state_relative_norm=surv/max(state,1e-30),
        readout_relative_norm=read/max(totalread,1e-30),read_efficiency=8*read/max(surv,1e-30)))
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 def savefig(fig,name):
  for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=170,bbox_inches='tight')
  plt.close(fig)
 def curve(ax,layer,variant,query,metric,style='-',label=None):
  rows=[r for r in grouped if r['layer']==layer and r['variant']==variant and r['query']==query]
  ages=sorted(set((r['age_low'],r['age_high']) for r in rows));y=np.array([[np.mean([r[metric] for r in rows if r['seed']==s and r['age_low']==lo]) for lo,hi in ages] for s in SEEDS])
  y=np.maximum(y,1e-14);x=np.arange(len(ages));ax.plot(x,y.mean(0),style,marker='o',color=COL[variant],label=label or variant);ax.fill_between(x,y.min(0),y.max(0),color=COL[variant],alpha=.13)
  labels=[f'{lo//1024 if lo>=1024 else lo}{"k" if lo>=1024 else ""}–{hi//1024 if hi>=1024 else hi}{"k" if hi>=1024 else ""}' for lo,hi in ages]
  ax.set_xticks(x,labels);ax.set_yscale('log');ax.set_xlabel('Age of source writes (tokens)');ax.grid(axis='y',alpha=.2)
 for query in [16384,65536]:
  fig,axes=plt.subplots(4,2,figsize=(13,13),sharex=True)
  for l in range(4):
   for j,metric in enumerate(['state_relative_norm','readout_relative_norm']):
    ax=axes[l,j]
    for v in VAR:curve(ax,l,v,query,metric,label='Original 512-trained' if v=='original' else 'K + a_proj adapted on 16k')
    ax.set_title(f'Layer {l+1} · '+('remaining in state' if j==0 else 'contributing to head readout'));ax.set_ylabel('Band state norm / total state norm' if j==0 else 'Band readout norm / total readout norm');ax.tick_params(labelbottom=True);ax.legend(fontsize=8)
  fig.suptitle(f'Write-age decomposition at {query//1024}k · frozen realized input streams',fontsize=16)
  fig.text(.5,.01,'16 fresh series per seed; seeds 185/186/188. Bands span seed means. Norm ratios are not additive fractions; values below 1e−14 are clipped.',ha='center',fontsize=9)
  fig.tight_layout(rect=(0,.035,1,.96));savefig(fig,f'write_age_{query//1024}k')
 fig,axes=plt.subplots(3,2,figsize=(13,12),sharex=True,sharey=True)
 for row,seed in enumerate(SEEDS):
  for col,metric in enumerate(['state_relative_norm','readout_relative_norm']):
   ax=axes[row,col]
   for variant in VAR:
    rs=[r for r in grouped if r['seed']==seed and r['variant']==variant and r['query']==65536 and r['layer']==3]
    ages=sorted(set((r['age_low'],r['age_high']) for r in rs));means=np.array([np.mean([r[metric] for r in rs if r['age_low']==lo]) for lo,hi in ages])
    ax.plot(range(len(ages)),np.maximum(means,1e-6),'o-',color=COL[variant],label='Original 512-trained' if variant=='original' else '16k K + a_proj adapted')
   ax.set_xticks(range(5),['0–512','512–2k','2k–8k','8k–32k','32k–64k']);ax.set_yscale('log');ax.set_ylim(5e-7,1.5);ax.grid(axis='y',alpha=.2);ax.tick_params(labelbottom=True)
   ax.set_title(f'Seed {seed} · '+('remaining in final-layer state' if col==0 else 'contribution to final-layer head readout'))
   ax.set_ylabel('Band norm / total norm');ax.set_xlabel('Age of source writes (tokens)');ax.legend(fontsize=9)
 fig.suptitle('Old writes surviving versus being read · final layer at a 64k query',fontsize=16)
 fig.text(.5,.012,'Means over 16 fresh series per seed, combining all four heads. Norm ratios are not percentages of information; values below 1e−6 are clipped.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.04,1,.96));savefig(fig,'final_layer_by_seed')
 fig,axes=plt.subplots(2,2,figsize=(13,9))
 for l,ax in enumerate(axes.flat):
  for v in VAR:
   curve(ax,l,v,65536,'survival_ratio',label=f'{v} · actual update')
   curve(ax,l,v,65536,'scalar_only_survival',style='--',label=f'{v} · α decay only')
  ax.set_title(f'Layer {l+1}');ax.set_ylabel('Remaining norm / norm at end of write interval');ax.legend(fontsize=8)
 fig.suptitle('Survival of each age band · actual overwriting versus scalar decay alone',fontsize=15);fig.tight_layout(rect=(0,0,1,.95));savefig(fig,'survival_vs_alpha')
 fig,axes=plt.subplots(2,2,figsize=(13,9))
 for l,ax in enumerate(axes.flat):
  for v in VAR:curve(ax,l,v,65536,'read_efficiency',label=v)
  ax.set_title(f'Layer {l+1}');ax.set_ylabel('Read norm / (state norm × query norm)');ax.legend(fontsize=9)
 fig.suptitle('How strongly each surviving age band aligns with the query · 64k',fontsize=15)
 fig.text(.5,.01,'Combined across heads; query norm is approximately 1/8 after normalization and scaling. Zero surviving state is shown at the plotting floor.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.04,1,.95));savefig(fig,'read_alignment')
 fig,axes=plt.subplots(1,3,figsize=(17,5),sharey=True);colors={'original':'#888','adapted':'#0072B2','adapted_k_original_a':'#D55E00','original_k_adapted_a':'#009E73'}
 labels={'original':'Original K + original a_proj','adapted':'Adapted K + adapted a_proj','adapted_k_original_a':'Adapted K + original a_proj','original_k_adapted_a':'Original K + adapted a_proj'}
 for ax,seed in zip(axes,SEEDS):
  for condition,p in byseed[seed]['predictions'].items():ax.plot(hs,((p-reference['oracle'])**2).mean(0),'o-',label=labels[condition],color=colors[condition],ms=3)
  ax.plot(hs,((reference['bayes']-reference['oracle'])**2).mean(0),':',color='black',label='Bayes');ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k'],rotation=30);ax.set_xlabel('Evaluation history');ax.set_title(f'Seed {seed}');ax.grid(alpha=.2);ax.legend(fontsize=8)
 axes[0].set_ylabel('MSE against true conditional mean');fig.suptitle('Reverting parameters in the jointly adapted model · 512 fresh paired series',fontsize=15);fig.tight_layout(rect=(0,0,1,.94));savefig(fig,'parameter_reversions')
 fig,axes=plt.subplots(2,3,figsize=(16,7),sharex=True,sharey='row')
 for col,seed in enumerate(SEEDS):
  for row,metric in enumerate(['key_squared_cosine','query_key_squared_cosine']):
   ax=axes[row,col]
   for variant in VAR:
    rs=[r for r in byseed[seed]['geometry'] if r['layer']==3 and r['variant']==variant];lags=sorted(set(r['lag'] for r in rs))
    y=[np.mean([r[metric] for r in rs if r['lag']==lag]) for lag in lags];ax.plot(lags,y,'o-',color=COL[variant],label=variant)
   ax.set_xscale('log',base=2);ax.set_xlabel('Lag between tokens');ax.set_title(f'Seed {seed}');ax.set_ylabel('Mean squared key–key cosine' if row==0 else 'Mean squared query–past-key cosine');ax.grid(alpha=.2);ax.legend()
 fig.suptitle('Final-layer geometry · averages over four heads and 16 fresh series',fontsize=15);fig.tight_layout(rect=(0,0,1,.94));savefig(fig,'final_layer_key_geometry')
 fig,axes=plt.subplots(2,3,figsize=(16,7),layout='constrained')
 for j,seed in enumerate(SEEDS):
  d=byseed[seed];ss=[r for r in d['shared_inputs'] if r['input_variant']=='original'];g=d['gates']
  cosine=np.array([[np.mean([r['key_cosine'] for r in ss if r['layer']==l and r['head']==h]) for h in range(4)] for l in range(4)])
  ratio=np.array([[np.mean([r['old_mean_decay'] for r in ss if r['layer']==l and r['head']==h])/np.mean([r['new_mean_decay'] for r in ss if r['layer']==l and r['head']==h]) for h in range(4)] for l in range(4)])
  for i,(z,title,cm) in enumerate([(cosine,'Key cosine on identical layer inputs','viridis'),(np.log2(ratio),'Scalar timescale change on identical inputs','RdBu')]):
   ax=axes[i,j];im=ax.imshow(z,cmap=cm,aspect='auto',vmin=.94 if i==0 else -3,vmax=1 if i==0 else 3);ax.set_title(f'Seed {seed} · {title}',fontsize=10);ax.set_xticks(range(4),['H1','H2','H3','H4']);ax.set_yticks(range(4),['L1','L2','L3','L4']);fig.colorbar(im,ax=ax,shrink=.8,label='cosine' if i==0 else 'log2(after/before)')
   for l in range(4):
    for h in range(4):ax.text(h,l,f'{cosine[l,h]:.2f}' if i==0 else f'{ratio[l,h]:.2f}×',ha='center',va='center',fontsize=9,bbox={'facecolor':'white','alpha':.65,'edgecolor':'none','pad':1})
 fig.suptitle('Direct projection changes · both branches receive original-model hidden inputs',fontsize=15);savefig(fig,'shared_input_changes')
 for name,rows in [('metrics',metrics),('age_metrics',grouped)]:
  with (out/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 checks=dict(max_state_relative_error=max(r.get('state_relative_error',0) for r in allchecks),max_readout_relative_error=max(r.get('readout_relative_error',0) for r in allchecks),max_instrumentation_prediction_difference=max(r.get('instrumentation_prediction_max_abs',0) for r in allchecks))
 summary=dict(batch=a.batch,status='finished',seeds=SEEDS,checks=checks,worker_hours=hours,metrics=metrics)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 (out/'README.md').write_text('''# GDN memory diagnostics\n\nOriginal fixed-512 GDN and the 16k K+a_proj adaptation after 1,000 steps; seeds 185/186/188. Personal Modal inference only. Four original/adapted K/a_proj parameter combinations evaluated on the same 512 fresh AR(1) series, data seed 93050003. Sixteen of those series traced through all four layers and four heads at 16k and 64k.\n\nAge decomposition partitions the source term beta*v*k^T by write time, then propagates each band using all subsequent alpha*(I-beta*k*k^T) updates on the recorded input streams. The bands reconstruct the recurrent matrix and pre-normalization head readout. This is a conditional linear decomposition within each layer, not an attribution through the entire nonlinear model. Recent writes may encode much older observations. State and readout norm ratios are not additive information fractions; cancellation can make them exceed one. A nonzero readout contribution need not improve the forecast.\n\nSurvival is the norm at query divided by the band's norm at its final write. The scalar-only control suppresses delta-rule overwriting during subsequent propagation. It is an analytical reference on fixed activations, not a separately evaluated forecaster. For group plots, head matrices and readouts are concatenated before norms and per-series ratios; lines average series and seeds and bands span seed means. There are only 16 diagnostic series per seed.\n\nShared-input comparisons run original and adapted projections on identical recorded layer inputs, with the frozen short convolution and exact key normalization. They isolate direct branch changes from changes in upstream hidden inputs. Both original-input and adapted-input measurements are released; the figure uses original inputs.\n\nParameter reversions preserve all other tensors. Their accuracy tests dependence on jointly adapted parameters, not how separately optimized K-only or a_proj-only models would perform. No fitting, checkpoint selection, or gradient updates occur. Predictions, per-head measurements, verification checks, source snapshots, and resolved configs are included.\n\n'''+json.dumps(checks,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
