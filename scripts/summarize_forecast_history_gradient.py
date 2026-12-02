"""Verify and plot the matched forward-history versus gradient-history study."""
import argparse,json,hashlib,shutil,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
COL={'parent':'#888888','full':'#0072B2','detach':'#D55E00','reset':'#009E73'}
LAB={'parent':'Original 512-trained GDN','full':'Full 16k backpropagation','detach':'Carry state; detach every 512','reset':'Reset during training (512)'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--batch',required=True);p.add_argument('--partial',action='store_true');a=p.parse_args()
 control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.loads((control/'resolved_plan.json').read_text())
 out=ROOT/'results/2026-11-29-gdn-history-gradient';out.mkdir(exist_ok=True);curves={};man={};preds={};ref=None;hashes=set();verification=[];parent_repeats={};parent_hashes={}
 for c in plan['configs']:
  f=control/'artifacts'/c['run_name']
  if not (f/'manifest.json').exists():
   assert a.partial;continue
  m=json.loads((f/'manifest.json').read_text());s=c['training']['seed'];arm=c['arm'];man[s,arm]=m
  if m['status']!='finished':
   assert a.partial
   dest=out/'raw'/f.name;dest.mkdir(parents=True,exist_ok=True)
   shutil.copy2(f/'manifest.json',dest/'manifest.json')
   continue
  assert m['completed_steps']==1000 and m['training_positions']==131072000
  for n,sha in c['source_sha256'].items():assert hashlib.sha256((f/n).read_bytes()).hexdigest()==sha
  assert m['config']==c and m['parameters']==4484897
  hashes.add(m['training_data_sha256'])
  parent_hashes.setdefault(s,set()).add(c['checkpoint_sha256'])
  assert len(parent_hashes[s])==1
  r=dict(np.load(f/'test_reference.npz'))
  if ref is None:ref=r
  else:
   for k in ref:np.testing.assert_array_equal(ref[k],r[k])
  for step,label in [(0,'parent'),(1000,arm)]:
   pp=np.load(f/f'test_step_{step}.npz')['prediction'];assert np.isfinite(pp).all()
   mse=((pp-ref['oracle'])**2).mean(0)
   np.testing.assert_allclose(mse,[x['oracle_mse'] for x in m['test'][str(step)]],rtol=1e-10)
   if label=='parent':parent_repeats.setdefault(s,{})[arm]=pp
   else:preds[s,label]=pp;curves[s,label]=mse
  dest=out/'raw'/f.name;dest.mkdir(parents=True,exist_ok=True)
  for file in f.iterdir():
   if file.is_file():shutil.copy2(file,dest/file.name)
  verification.append(dict(seed=s,arm=arm,positions=m['training_positions'],seconds=m['elapsed_seconds'],training_sha256=m['training_data_sha256']))
 parent_audit={}
 for s,repeats in parent_repeats.items():
  pp=np.stack(list(repeats.values()));mm=((pp-ref['oracle'][None])**2).mean(1)
  # Average repeated risks, not predictions: the parent is not an ensemble.
  curves[s,'parent']=mm.mean(0)
  parent_audit[s]=dict(arms=list(repeats),mse_by_arm=mm.tolist(),mse_min=mm.min(0).tolist(),mse_max=mm.max(0).tolist(),max_abs_prediction_spread=float((pp.max(0)-pp.min(0)).max()))
 if not a.partial:assert len(curves)==12 and len(hashes)==1 and all(len(v)==3 for v in parent_repeats.values())
 assert len(hashes)<=1
 complete_seeds=[s for s in [185,186,188] if all((s,arm) in curves for arm in LAB)]
 missing=[dict(seed=s,arm=arm) for s in [185,186,188] for arm in ['full','detach','reset'] if (s,arm) not in curves]
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 def save(name):
  for ext in ['png','pdf']:plt.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close()
 hs=np.array([512,1024,2048,4096,8192,16384,32768,65536])
 def style(ax):
  ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(hs,['512','1k','2k','4k','8k','16k','32k','64k']);ax.grid(alpha=.2);ax.set_xlabel('Evaluation history');ax.set_ylabel('MSE against true conditional mean')
 if ref is not None:
  bayes=((ref['bayes']-ref['oracle'])**2).mean(0)
  fig,axs=plt.subplots(1,3,figsize=(17,5),sharey=True)
  for ax,s in zip(axs,[185,186,188]):
   for arm in LAB:
    if (s,arm) in curves:ax.plot(hs,curves[s,arm],'o-',color=COL[arm],label=LAB[arm])
   ax.plot(hs,bayes,'k:',label='Bayes');style(ax);ax.set_title(f'Seed {s}')
   absent=[LAB[arm] for arm in ['full','detach','reset'] if (s,arm) not in curves]
   if absent:ax.text(.03,.03,'Missing final result:\n'+', '.join(absent),transform=ax.transAxes,fontsize=9,bbox=dict(facecolor='white',edgecolor='.8',alpha=.9))
  axs[0].legend(fontsize=8);fig.suptitle('Matched training ablation · 16k streams, 512-step boundaries, 1,000 steps\nAll evaluation uses ordinary full-history inference');fig.tight_layout();save('history_by_seed')
  fig,ax=plt.subplots(figsize=(10,6))
  for arm in LAB:
   yy=[curves[s,arm] for s in complete_seeds]
   if yy:
    yy=np.stack(yy);ax.plot(hs,yy.mean(0),'o-',color=COL[arm],label=LAB[arm]);ax.fill_between(hs,yy.min(0),yy.max(0),color=COL[arm],alpha=.1)
  ax.plot(hs,bayes,'k:',label='Bayes');style(ax);ax.legend(fontsize=9);ax.set_title('Full versus detached carry versus reset training\nMean and range across matched seeds '+', '.join(map(str,complete_seeds))+'; 2,048 fresh series');fig.tight_layout();save('history_mean')
 fig,axs=plt.subplots(1,3,figsize=(17,5),sharey=True)
 for ax,s in zip(axs,[185,186,188]):
  for arm in ['full','detach','reset']:
   m=man.get((s,arm),{});v=m.get('validation',{});steps=sorted(map(int,v))
   if steps:ax.plot(steps,[v[str(t)][-1]['oracle_mse'] for t in steps],'o-',color=COL[arm],label=LAB[arm])
  ax.set_yscale('log');ax.set_xlabel('Adaptation steps');ax.set_ylabel('64k validation conditional-mean MSE');ax.grid(alpha=.2);ax.set_title(f'Seed {s}')
 axs[0].legend(fontsize=8);fig.suptitle('Validation learning curves · same 256 series · final checkpoint is primary');fig.tight_layout();save('learning_curves')
 rows=[dict(seed=s,condition=arm,history=int(h),mse=float(y[i])) for (s,arm),y in curves.items() for i,h in enumerate(hs)]
 paired=[];rng=np.random.default_rng(93090004)
 for s in [185,186,188]:
  for aa,bb in [('detach','full'),('reset','detach'),('reset','full')]:
   if (s,aa) not in preds or (s,bb) not in preds:continue
   for h in [16384,65536]:
    j=list(hs).index(h);delta=(preds[s,aa][:,j]-ref['oracle'][:,j])**2-(preds[s,bb][:,j]-ref['oracle'][:,j])**2
    means=[]
    for _ in range(20):means.extend(delta[rng.integers(0,len(delta),size=(100,len(delta)))].mean(1))
    paired.append(dict(seed=s,arm_a=aa,arm_b=bb,history=h,error_difference=float(delta.mean()),ratio=float(curves[s,aa][j]/curves[s,bb][j]),series_bootstrap_95=np.quantile(means,[.025,.975]).tolist()))
 (out/'summary.json').write_text(json.dumps(dict(complete_seeds=complete_seeds,missing_final_results=missing,metrics=rows,paired=paired,verification=verification,parent_repeat_audit=parent_audit),indent=2));shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
 if rows:
  with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 completion_note=('Eight runs finished. Detached-carry seed 188 was terminated after 972 recorded steps during a Modal connection failure. Its latest durable model/optimizer checkpoint is step 500; no final test result exists. The original manifest still says `training`, but the remote call reports `TERMINATED`. No retry has been submitted. The mean comparison uses only the two complete matched seeds, 185 and 186; the per-seed figure also shows the completed seed-188 arms. All completed runs reached their prescribed 1,000 steps.' if missing else 'All nine runs finished their prescribed 1,000 steps. Means and observed ranges use all three matched seeds.')
 (out/'README.md').write_text("""# Forward-history versus gradient-history ablation

Nine runs compare full long-context backpropagation, carried state with gradients detached every 512 positions, and state reset every 512 positions. Seeds are 185, 186 and 188. Each seed's three arms start from the same fixed-512-trained, 4-layer x width-256 GDN parent.

## Completion status

COMPLETION_NOTE

## Matched protocol

All arms use identical 16k AR(1) streams, all-position noisy-target loss, 1,000 fresh-Adam updates, and 131.072M added positions. State includes recurrent matrices and convolution caches. Each update uses eight streams, microbatch two, and four accumulation passes; weights update only after the complete batch. All parameters are trainable. Clip norm is 1 after accumulation. LR warms from 3e-6 to 3e-5 over 40 steps, then decays by cosine to 3e-6. Workers use personal Modal A100 80GB GPUs with 90-minute caps and no automatic retries.

The validated implementation batches feed-forward computation by layer while preserving the specified recurrent and convolution gradient boundaries. The separate benchmark checked forward outputs, parameter gradients, and prefix-gradient blocking against the original segmented implementation. Its source hashes are recorded in the run configurations. Evaluation always restores ordinary full-history inference.

## Evaluation and figures

The final 1,000-step checkpoint is primary. All models use the same 2,048 fresh test series (seed 93090003); development uses 256 series (seed 93090001). Training streams use seed 94030003 across arms and model seeds. Parent checkpoints received 327.68M positions; adapted checkpoints received 458.752M cumulatively.

- `history_by_seed`: all three conditions, original parent, and Bayes reference at each test history, separately for each seed.
- `history_mean`: means and observed ranges across complete matched seeds only. Bands are not confidence intervals.
- `learning_curves`: full-history 64k validation error versus adaptation steps.

Paired bootstrap intervals in `summary.json` resample test series within each model seed; they do not measure uncertainty across training seeds. Raw predictions, references, logs, source snapshots and configs are retained. Checkpoints remain on personal Modal.

The parent curve averages the risks from repeated evaluations of each unchanged checkpoint across its three workers; it does not average their predictions into an ensemble. These repeats are not additional training seeds. Small worker-to-worker numerical differences were observed at initial validation despite identical checkpoint hashes. `parent_repeat_audit` records the final repeated-evaluation spread rather than assuming bitwise-identical predictions.

## Interpretation

Full versus detached carry measures the contribution of gradients crossing 512-step boundaries under this recipe. Detached carry versus reset measures carried-state exposure under truncated gradients. Reset clears convolution state as well as recurrent state. Equal steps and positions do not imply equal computational cost or equally optimal optimization. These are continuation experiments, not training from random initialization.
""".replace('COMPLETION_NOTE',completion_note))

 print(json.dumps([r for r in rows if r['history']==65536],indent=2))
if __name__=='__main__':main()
