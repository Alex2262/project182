"""Plot held-out evidence-response and restricted key-update analyses."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];SEEDS=[185,186,188];BASE=['original','adapt4096','adapt8192','adapt16384']
COL={'original':'#888888','adapt4096':'#D55E00','adapt8192':'#009E73','adapt16384':'#0072B2'}
LABEL={'original':'Original 512-trained','adapt4096':'Adapted at 4k','adapt8192':'Adapted at 8k','adapt16384':'Adapted at 16k'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/a.batch;p=json.loads((control/'resolved_plan.json').read_text())
 out=ROOT/'results/2026-11-28-gdn-key-structure';out.mkdir(exist_ok=True)
 preds={};geometry={};shared={};ref=None;man=[]
 for c in p['configs']:
  d=control/'artifacts'/c['run_name'];m=json.loads((d/'manifest.json').read_text());assert m['status']=='finished';man.append(m)
  r=dict(np.load(d/'reference.npz'))
  if ref is None:ref=r
  else:
   for k in r:np.testing.assert_array_equal(ref[k],r[k])
  s=c['seed'];preds[s]=dict(np.load(d/'predictions.npz'));geometry[s]=json.loads((d/'weight_geometry.json').read_text());shared[s]=json.loads((d/'shared_inputs.json').read_text())
  ck=json.loads((d/'checks.json').read_text());assert all(r.get('parameters_unchanged',True) for r in ck)
  dest=out/'raw'/d.name;dest.mkdir(parents=True,exist_ok=True)
  for f in d.iterdir():
   if f.is_file():shutil.copy2(f,dest/f.name)
 hs=ref['histories'];oracle=ref['oracle'];db=ref['bayes']-ref['suffix_bayes'];bpower=(db*db).mean(0)
 curves={s:{k:((v-oracle)**2).mean(0) for k,v in pp.items()} for s,pp in preds.items()}
 response=[]
 for s in SEEDS:
  for name in BASE:
   df=preds[s][name]-preds[s][name+'_suffix']
   for j,h in enumerate(hs):
    response.append(dict(seed=s,condition=name,history=int(h),mse_full=float(curves[s][name][j]),mse_suffix=float(curves[s][name+'_suffix'][j]),bayes_delta_power=float(bpower[j]),response_slope=float(np.dot(df[:,j],db[:,j])/np.dot(db[:,j],db[:,j])) if bpower[j]>0 else None,normalized_delta_error=float(((df[:,j]-db[:,j])**2).mean()/bpower[j]) if bpower[j]>0 else None,correlation=float(np.corrcoef(df[:,j],db[:,j])[0,1]) if bpower[j]>0 and df[:,j].std()>0 else None))
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 def save(name):
  for ext in ['png','pdf']:plt.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close()
 def hist(ax):ax.set_xscale('log',base=2);ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k']);ax.grid(alpha=.2);ax.set_xlabel('Evaluation history')
 fig,axes=plt.subplots(1,3,figsize=(16,4.8),sharey=True)
 for ax,s in zip(axes,SEEDS):
  for name in BASE:
   ax.plot(hs,curves[s][name],'o-',color=COL[name],label=LABEL[name]);ax.plot(hs,curves[s][name+'_suffix'],'--',color=COL[name],alpha=.8)
  ax.plot(hs,((ref['bayes']-oracle)**2).mean(0),'k:',label='Bayes full');ax.plot(hs,((ref['suffix_bayes']-oracle)**2).mean(0),'k--',label='Bayes latest512');hist(ax);ax.set_yscale('log');ax.set_title(f'Seed {s}');ax.set_ylabel('Conditional-mean MSE')
 axes[0].legend(fontsize=8);fig.suptitle('Fresh 512 series · solid = full history; dashed = latest 512 replay');fig.tight_layout();save('evidence_accuracy')
 fig,axes=plt.subplots(2,3,figsize=(16,8),sharex=True)
 for j,s in enumerate(SEEDS):
  for name in BASE:
   rr=[r for r in response if r['seed']==s and r['condition']==name and r['history']>512]
   for row,key in enumerate(['response_slope','normalized_delta_error']):axes[row,j].plot([r['history'] for r in rr],[r[key] for r in rr],'o-',color=COL[name],label=LABEL[name])
  for row in range(2):hist(axes[row,j]);axes[row,j].axhline(1,color='k',ls=':');axes[row,j].set_title(f'Seed {s}')
  axes[0,j].set_ylabel('Slope of model change vs Bayes change\n1 = correct average scale')
  axes[1,j].set_ylabel('Mean squared change error / Bayes change power\n0 = exact match; 1 = no response');axes[1,j].set_yscale('log')
 axes[0,0].legend(fontsize=8);fig.suptitle('Does adding old history move predictions in the Bayesian direction?');fig.tight_layout();save('evidence_response')
 fig,axes=plt.subplots(1,3,figsize=(16,4.5),sharex=True,sharey=True)
 order=np.argsort(db[:,-1]);bins=np.array_split(order,16);xx=np.array([db[ix,-1].mean() for ix in bins])
 for ax,s in zip(axes,SEEDS):
  for name in BASE:
   df=preds[s][name][:,-1]-preds[s][name+'_suffix'][:,-1];yy=np.array([df[ix].mean() for ix in bins]);ax.plot(xx,yy,'o-',color=COL[name],label=LABEL[name])
  ax.plot([xx.min(),xx.max()],[xx.min(),xx.max()],'k:',label='Bayes response');ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5);ax.set_xlabel('Bayes forecast change, full minus latest512');ax.set_ylabel('Model forecast change');ax.set_title(f'Seed {s}');ax.grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.suptitle('64k query · 16 equal-count bins of Bayesian forecast change');fig.tight_layout();save('evidence_binned64k')
 fig,axes=plt.subplots(1,3,figsize=(15,4.8),sharey=True)
 for ax,s in zip(axes,SEEDS):
  for name in BASE[1:]:
   vals=[curves[s][f'{name}_rank{r}'][-1] for r in [1,4,16]]+[curves[s][name][-1]]
   ax.plot(range(4),vals,'o-',color=COL[name],label=LABEL[name])
  ax.axhline(curves[s]['original'][-1],color='gray',ls='--',label='Original');ax.set_xticks(range(4),['1','4','16','Full']);ax.set_xlabel('Retained rank of key update in each layer');ax.set_ylabel('64k conditional-mean MSE');ax.set_yscale('log');ax.set_title(f'Seed {s}');ax.grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.suptitle('Truncate existing K updates; keep corresponding adapted a_proj unchanged');fig.tight_layout();save('rank_accuracy64k')
 fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
 for j,s in enumerate(SEEDS):
  for l in range(4):
   rr=[next(r for r in geometry[s] if r['condition']==name and r['layer']==l) for name in BASE[1:]]
   for row,key in enumerate(['direction_coefficient','direction_explained_fraction']):axes[row,j].plot([4,8,16],[r[key] for r in rr],'o-',label=f'Layer {l+1}')
  for row in range(2):axes[row,j].set_xticks([4,8,16]);axes[row,j].set_xlabel('Adaptation history (k)');axes[row,j].grid(alpha=.2);axes[row,j].set_title(f'Seed {s}')
  axes[0,j].set_ylabel('Coefficient along the 16k update direction');axes[1,j].set_ylabel('Fraction of update squared norm explained')
 axes[0,0].legend();fig.suptitle('Do shorter-context adaptations follow the same key-update direction?');fig.tight_layout();save('key_direction')
 fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
 for ax,s in zip(axes,SEEDS):
  for name in BASE[1:3]:
   ax.plot(hs,curves[s][name],'o-',color=COL[name],label=LABEL[name]+' actual')
   ax.plot(hs,curves[s][name+'_direction16k'],'o--',color=COL[name],label=LABEL[name]+' along 16k direction')
  hist(ax);ax.set_yscale('log');ax.set_ylabel('Conditional-mean MSE');ax.set_title(f'Seed {s}')
 axes[0].legend(fontsize=8);fig.tight_layout();save('direction_accuracy')
 fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
 for ax,s in zip(axes,SEEDS):
  for layer in range(4):
   y=[np.mean([1-r['original_cosine'] for r in shared[s] if r['layer']==layer and r['condition']==name]) for name in BASE[1:]]
   ax.plot([4,8,16],y,'o-',label=f'Layer {layer+1}')
  ax.set_xticks([4,8,16]);ax.set_xlabel('Adaptation history (k)');ax.set_ylabel('Mean 1 - cosine to original key');ax.set_title(f'Seed {s}');ax.grid(alpha=.2)
 axes[0].legend();fig.suptitle('Normalized key changes on identical original-model layer inputs')
 fig.text(.5,-.01,'Four fresh 16k series; average over positions and four heads per layer. Larger means a larger angular change.',ha='center',fontsize=10)
 fig.tight_layout();save('shared_key_shift')
 metrics=[dict(seed=s,condition=name,history=int(h),mse=float(v[j])) for s,pp in curves.items() for name,v in pp.items() for j,h in enumerate(hs)]
 summary=dict(metrics=metrics,response=response,weight_geometry=geometry,shared_inputs=shared,worker_hours=sum(m['elapsed_seconds'] for m in man)/3600)
 (out/'summary.json').write_text(json.dumps(summary,indent=2));shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 (out/'README.md').write_text('''# Existing-checkpoint key structure and evidence-response diagnostics

Three inference-only personal A100-80GB workers, seeds 185/186/188. Original fixed-512 models plus existing K+a_proj adaptations at 4k/8k/16k (1,000 steps and equal 131.072M added positions). All variants use 512 fresh paired series, seed 93060003, evaluation histories 512 through 64k. No parameters are optimized or selected using these data. Full and latest512 predictions end at the same query; suffix Bayesian reference accounts for the first visible observation. Quadrature convergence checked.

Evidence response compares full-minus-suffix model changes with full-minus-suffix Bayes changes. A slope of one only establishes average scale; normalized response error and actual forecast MSE must be inspected as well. Full and suffix errors may cancel in their difference. These are end-to-end behavioral diagnostics, not unique localization of a mechanism. Conditional-prefix resampling is not part of this batch.

For each layer within a seed, approximate the 4k/8k weight delta by its scalar projection onto the 16k delta; report coefficient and residual norm and evaluate the replacement with the corresponding a_proj unchanged. The projection fits weights, not forecast labels. Shared-input normalized key measurements use four fresh original-model streams of length16k, including frozen convolution and activation. They isolate projection changes on fixed inputs, not changed upstream features. Keys or heads are not aligned across independent seeds.

Rank1/4/16 conditions truncate the SVD of each existing key delta and preserve corresponding adapted a_proj. This tests post-hoc compressibility, not whether low-rank training can discover a repair. Low-rank variants change all four key projections together. Float64 SVD reconstruction checked; all checkpoint hashes and inference parameter hashes verified. Resulting predictions and source snapshots are released.
''')
 print(json.dumps({'64k_response':[r for r in response if r['history']==65536],'64k_metrics':[r for r in metrics if r['history']==65536],'worker_hours':summary['worker_hours']},indent=2))
if __name__=='__main__':main()
