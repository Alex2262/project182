"""Paired finite-response analysis; centered perturbations, no gradient claim."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/2026-11-30-sensitivity-audit'
PREP=ROOT/'results/2026-11-30-cpu-predictor-audit'
LABEL={'gdn512':'GDN 512','gdn1024':'GDN 1k','gdn2048':'GDN 2k','gdn4096':'GDN 4k','reset':'Reset continuation','detach':'Detached carry','full':'GDN + 16k full backprop','transformer':'Transformer 512'}
COLORS={'gdn512':'#d76a19','gdn1024':'#e5a225','gdn2048':'#aa6bb3','gdn4096':'#6b479c','full':'#268757','transformer':'#2867b2','detach':'#5ea49b','reset':'#b85e63'}
def main():
    p=json.loads((PREP/'perturbation_plan.json').read_text());cases=p['cases'];b=np.load(PREP/'perturbations/bayes_references.npz')['forecast']
    m=json.loads((OUT/'raw/manifest.json').read_text());rows=[]
    manifests=list((OUT/'raw').glob('manifest_alex_*.json'))
    if manifests:
        all_m=[json.loads(f.read_text()) for f in manifests];done={}
        for entry in all_m:
            for cp in entry['completed']:done[cp['label']]=cp
        m=dict(m,completed=list(done.values()),elapsed_seconds=sum(x['elapsed_seconds'] for x in all_m),status='finished' if len(done)==24 else m['status'])
    if m['status']!='finished':m['completed']=[c for c in m['completed'] if (OUT/'raw'/f"{c['label']}.npz").exists()]
    pairs={}
    for i,c in enumerate(cases):pairs.setdefault((c['history'],c['age_min'],c['age_max'],c['direction'],c['epsilon']),{})[c['sign']]=i
    for cp in m['completed']:
        d=np.load(OUT/'raw'/f"{cp['label']}.npz");pred=d['prediction']
        assert pred.shape==b.shape and np.isfinite(pred).all()
        for key,indices in pairs.items():
            t,lo,hi,kind,eps=key;im=indices[-1];ip=indices[1]
            dm=(pred[ip].astype(float)-pred[im].astype(float))/2;db=(b[ip]-b[im])/2
            aligned=pairs[(t,lo,hi,'aligned',eps)];ba=(b[aligned[1]]-b[aligned[-1]])/2
            denom=float(np.dot(ba,ba));assert denom>0
            row=dict(condition=cp['condition'],seed=cp['seed'],history=t,age_min=lo,age_max=hi,direction=kind,epsilon=eps,
                 response_rms=float(np.sqrt(np.mean(dm**2))),bayes_response_rms=float(np.sqrt(np.mean(db**2))),
                 normalized_response_rms=float(np.sqrt(np.dot(dm,dm)/denom)),normalized_bayes_rms=float(np.sqrt(np.dot(db,db)/denom)),
                 aligned_gain=float(np.dot(dm,ba)/denom),relative_response_error=float(np.sqrt(np.dot(dm-db,dm-db)/denom)),
                 repeat_base_max_abs=cp['repeat_max_abs'])
            rows.append(row)
    summary=dict(status=m['status'],completed_checkpoints=len(m['completed']),rows=rows,
        definition='Centered finite response (forecast on plus input minus forecast on minus input)/2. Gain projects model aligned response onto exact Bayes aligned response, without fitting an intercept. Orthogonal response is normalized by aligned Bayes response at the same age, history, epsilon.',
        limitations=['Finite perturbations, not exact model gradients; BF16 forward arithmetic.', 'Directions are locally Bayes-aligned or orthogonal at each original series; orthogonality does not imply zero finite response.', '128 series drawn from the repeatedly inspected canonical validation cohort.', 'Shading spans model seeds, not confidence intervals.', 'Continuation models have additional training positions.'])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    def select(cond,t,kind,eps):return [r for r in rows if r['condition']==cond and r['history']==t and r['direction']==kind and r['epsilon']==eps]
    def curves(ax,conds,t,kind,eps,field):
        for cond in conds:
            rr=select(cond,t,kind,eps)
            if not rr:continue
            ages=sorted({r['age_min'] for r in rr});a=np.array([[r[field] for r in rr if r['age_min']==age] for age in ages])
            ax.plot(range(len(ages)),a.mean(1),'-o',color=COLORS[cond],label=LABEL[cond],ms=4)
            ax.fill_between(range(len(ages)),a.min(1),a.max(1),color=COLORS[cond],alpha=.12)
        ax.set_xticks(range(4),['1–512','513–2k','2k–8k','8k–16k']);ax.set_xlabel('Age of perturbed observations (steps before query)');ax.grid(alpha=.2)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    mainconds=['gdn512','gdn4096','full','transformer'];eps=.015
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    curves(axes[0],mainconds,16384,'aligned',eps,'aligned_gain');axes[0].axhline(1,color='black',ls='--',label='Bayes = 1');axes[0].set_yscale('symlog',linthresh=.03);axes[0].set_ylim(-.03,30);axes[0].set_yticks([0,.03,.1,.3,1,3,10,30],['0','.03','.1','.3','1','3','10','30']);axes[0].set(title='Response in the Bayes-relevant direction',ylabel='Response gain relative to Bayes');axes[0].legend(fontsize=8)
    curves(axes[1],mainconds,16384,'orthogonal',eps,'normalized_response_rms')
    rr=select(next((c for c in mainconds if select(c,16384,'orthogonal',eps)),mainconds[0]),16384,'orthogonal',eps)
    if rr:
        ages=sorted({r['age_min'] for r in rr});axes[1].plot(range(len(ages)),[next(r['normalized_bayes_rms'] for r in rr if r['age_min']==a) for a in ages],'k--',label='Exact finite Bayes response')
    axes[1].set(title='Response in a locally Bayes-orthogonal direction',ylabel='RMS response / Bayes aligned RMS response');axes[1].legend(fontsize=8)
    fig.suptitle('16k history · perturbation RMS = 0.015 (3% of innovation std)\n128 paired series; lines average seeds, shading spans seeds');fig.tight_layout();fig.savefig(OUT/'sensitivity_16k.png',dpi=180);fig.savefig(OUT/'sensitivity_16k.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    curves(ax,mainconds,16384,'aligned',.015,'aligned_gain');ax.axhline(1,color='black',ls='--',label='Bayes response')
    ax.set_yscale('symlog',linthresh=.03);ax.set_ylim(-.03,30);ax.set_yticks([0,.03,.1,.3,1,3,10,30],['0','.03','.1','.3','1','3','10','30'])
    ax.set_ylabel('Response gain relative to Bayes');ax.legend(fontsize=9)
    ax.set_title('Which ages of evidence change the forecast?\n16k history · 1 = matched gain; above 1 = stronger, below 1 = weaker')
    fig.text(.5,.01,'128 paired series; means and ranges across three seeds; perturbation RMS 0.015',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.03,1,1));fig.savefig(OUT/'aligned_response.png',dpi=180);fig.savefig(OUT/'aligned_response.pdf');plt.close(fig)
    conds=[c for c in LABEL if any(r['condition']==c for r in rows)]
    fig,axes=plt.subplots(1,3,figsize=(14,5),sharey=True)
    for ax,t in zip(axes,[2048,8192,16384]):
        ages=sorted({r['age_min'] for r in rows if r['history']==t});a=np.array([[np.mean([r['aligned_gain'] for r in select(c,t,'aligned',eps) if r['age_min']==age]) for age in ages] for c in conds])
        im=ax.imshow(np.maximum(a,.03),aspect='auto',cmap='viridis',norm=LogNorm(vmin=.03,vmax=32))
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if a[i,j]<1 else 'black')
        ax.set_xticks(range(len(ages)),[['1–512','513–2k','2k–8k','8k–16k'][[1,513,2049,8193].index(age)] for age in ages],rotation=20);ax.set_title(f'History {t//1024}k');ax.set_xlabel('Observation age')
    axes[0].set_yticks(range(len(conds)),[LABEL[c] for c in conds]);fig.suptitle('Bayes-aligned response gain · 1 = matched gain along the Bayes response\nMean across seeds; colors clipped below 0.03; cell values are unclipped');fig.tight_layout(rect=(0,0,.92,1));cax=fig.add_axes([.94,.2,.015,.6]);fig.colorbar(im,cax=cax);fig.savefig(OUT/'gain_by_history.png',dpi=180);fig.savefig(OUT/'gain_by_history.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for ax,epsilon in zip(axes,[.005,.015,.05]):
        curves(ax,mainconds,16384,'aligned',epsilon,'aligned_gain');ax.axhline(1,color='black',ls='--');ax.set_yscale('symlog',linthresh=.03);ax.set_title(f'Perturbation RMS {epsilon:g}');ax.set_xlabel('Observation age')
    axes[0].set_ylabel('Bayes-aligned response gain');axes[-1].legend(fontsize=8);fig.suptitle('Perturbation-size sensitivity at 16k history');fig.tight_layout();fig.savefig(OUT/'perturbation_sizes.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
    for ax,seed in zip(axes,[185,186,188]):
        for cond in mainconds:
            use_seed=187 if cond=='transformer' and seed==188 else seed
            rr=sorted([r for r in select(cond,16384,'aligned',.015) if r['seed']==use_seed],key=lambda r:r['age_min'])
            if rr:ax.plot(range(len(rr)),[r['aligned_gain'] for r in rr],'-o',color=COLORS[cond],label=LABEL[cond]+(f' (seed {use_seed})' if use_seed!=seed else ''),ms=4)
        ax.axhline(1,color='black',ls='--');ax.set_yscale('symlog',linthresh=.03);ax.set_xticks(range(4),['1–512','513–2k','2k–8k','8k–16k'],rotation=20);ax.set_title(f'GDN seed {seed}');ax.set_xlabel('Observation age');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Bayes-aligned response gain');fig.suptitle('Individual seeds · 16k history · perturbation RMS 0.015\nTransformer seed 187 is shown explicitly beside GDN seed 188; these are not a paired training seed')
    fig.tight_layout();fig.savefig(OUT/'sensitivity_by_seed.png',dpi=180);fig.savefig(OUT/'sensitivity_by_seed.pdf');plt.close(fig)
    classical=OUT/'classical_sensitivity.npz'
    if classical.exists():
        q=np.load(classical);fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for ax,cond in zip(axes,['gdn512','gdn4096']):
            curves(ax,[cond],16384,'aligned',.015,'aligned_gain')
            for hidx,half in enumerate(q['half_lives']):
                gains=[]
                for age in [1,513,2049,8193]:
                    key=next(k for k in pairs if k[0]==16384 and k[1]==age and k[3]=='aligned' and k[4]==.015);ix=pairs[key]
                    db=(b[ix[1]]-b[ix[-1]])/2;dm=(q['prediction'][ix[1],hidx]-q['prediction'][ix[-1],hidx])/2
                    gains.append(np.dot(dm,db)/np.dot(db,db))
                ax.plot(range(4),gains,'--',label=f'Discounted regression, half-life {half}',color='gray' if hidx==0 else 'black')
            ax.axhline(1,color='#2867b2',ls=':',label='Bayes = 1');ax.set_yscale('symlog',linthresh=.03);ax.set_ylim(-.03,30);ax.set_yticks([0,.03,.1,.3,1,3,10,30],['0','.03','.1','.3','1','3','10','30']);ax.set_title(LABEL[cond]);ax.set_ylabel('Bayes-aligned response gain');ax.legend(fontsize=8)
        fig.suptitle('Does the response resemble discounted evidence?\n16k history; perturbation RMS 0.015; reference half-lives fixed from the prior predictor grid')
        fig.tight_layout();fig.savefig(OUT/'discounted_response_comparison.png',dpi=180);fig.savefig(OUT/'discounted_response_comparison.pdf');plt.close(fig)
    print(json.dumps(dict(status=m['status'],completed=len(m['completed']),worker_seconds=m['elapsed_seconds'],repeat_max=max([x['repeat_max_abs'] for x in m['completed']],default=0))))
if __name__=='__main__':main()
