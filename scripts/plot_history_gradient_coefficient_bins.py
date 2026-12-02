"""Describe plateau across AR coefficients using released predictions only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/2026-11-29-gdn-history-gradient'
SEEDS=[185,186,188]
refs=[];preds=[]
for seed in SEEDS:
    p=OUT/'raw'/f'alex_261129_history_gradient_185702_full_s{seed}'
    refs.append(dict(np.load(p/'test_reference.npz')))
    preds.append(np.load(p/'test_step_1000.npz')['prediction'])
r=refs[0]
for other in refs[1:]:
    for k in r:np.testing.assert_array_equal(r[k],other[k])
h=r['histories'];a=np.abs(r['theta'].reshape(-1))
errors=(np.stack(preds)-r['oracle'][None])**2
bayes=(r['bayes']-r['oracle'])**2
fig,axes=plt.subplots(1,4,figsize=(16,4.4),sharey=True)
rows=[]
for ax,(lo,hi) in zip(axes,[(0,.3),(.3,.6),(.6,.8),(.8,.95)]):
    mask=(a>=lo)&(a<hi);m=errors[:,mask].mean(1);b=bayes[mask].mean(0)
    ax.plot(h,m.mean(0),'o-',label='Full 16k backpropagation',color='#0072B2')
    ax.fill_between(h,m.min(0),m.max(0),alpha=.15,color='#0072B2')
    ax.plot(h,b,'k:',label='Bayes')
    ax.set_xscale('log',base=2);ax.set_yscale('log')
    ax.set_xticks(h,['512','1k','2k','4k','8k','16k','32k','64k'],rotation=30)
    ax.set_title(f'{lo:g} ≤ |a| < {hi:g}\n{mask.sum()} series')
    ax.set_xlabel('Evaluation history');ax.grid(alpha=.2)
    shares=errors[:,mask,-1].sum(1)/errors[:,:,-1].sum(1)
    rows.append(dict(abs_coefficient_interval=[lo,hi],series=int(mask.sum()),histories=h.tolist(),seed_mse=m.tolist(),bayes_mse=b.tolist(),fraction_of_64k_error_by_seed=shares.tolist()))
axes[0].set_ylabel('MSE against true conditional mean')
axes[0].legend(fontsize=8)
fig.suptitle('Full-backpropagation plateau across coefficient ranges\nMean and range across seeds 185, 186, 188; existing test predictions')
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(OUT/f'plateau_by_coefficient.{ext}',dpi=180,bbox_inches='tight')
(OUT/'plateau_by_coefficient.json').write_text(json.dumps(dict(seeds=SEEDS,bins=rows,interpretation='Descriptive analysis of previously inspected test predictions; bins partition series by the true coefficient, which is used only by the evaluator.'),indent=2))
print('Saved coefficient-bin diagnostic from existing predictions; no GPU used.')
