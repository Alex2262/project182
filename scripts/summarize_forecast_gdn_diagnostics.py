"""Validate and plot frozen GDN gate profiles and fixed-query history replay."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LENGTHS=(512,1024,2048,4096);SEEDS=(185,186);COLORS=['black','tab:blue','tab:orange','tab:green']

def dump_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.loads((control/'resolved_plan.json').read_text())
    out=ROOT/'results/2026-11-25-gdn-gates-replay';out.mkdir(exist_ok=True)
    groups={};profiles={};aggregates={};rows=[];gate_rows=[];manifests=[];ref0=None
    for c in plan['configs']:
        p=control/'artifacts'/c['run_name'];m=json.loads((p/'manifest.json').read_text());assert m['status']=='finished'
        assert m['parameter_sha256_before']==m['parameter_sha256_after'] and m['instrumentation_max_abs_difference']==0
        assert m['previous_endpoint_max_abs_difference']<=1e-6
        manifests.append(m);key=(c['training']['lengths'][0],c['training']['seed'])
        with np.load(p/'reference.npz') as z:ref={k:z[k] for k in z.files}
        if ref0 is not None:
            for k in ['theta','oracle','query_value','windows']:np.testing.assert_array_equal(ref[k],ref0[k])
            np.testing.assert_allclose(ref['bayes_mean'],ref0['bayes_mean'],rtol=0,atol=1e-12)
        else:ref0=ref
        with np.load(p/'replay_predictions.npz') as z:pred=z['prediction'];windows=z['windows']
        assert pred.shape==(512,8) and np.isfinite(pred).all();errors=(pred-ref['oracle'][:,None])**2
        changes=(pred-pred[:,-1,None])**2;groups[key]=(errors.mean(0),changes.mean(0))
        for j,w in enumerate(windows):
            delta=errors[:,j]-errors[:,-1]
            rows.append(dict(train_context=key[0],seed=key[1],window=int(w),mse=float(errors[:,j].mean()),change_from_full_mse=float(changes[:,j].mean()),error_minus_full=float(delta.mean()),paired_series_se=float(delta.std(ddof=1)/np.sqrt(512))))
        with np.load(p/'gate_profiles.npz') as z:profile={k:z[k] for k in z.files}
        for name in ['neg_log_alpha','alpha','beta','beta_square','beta_low','beta_high']:
            assert profile[name].shape==(128,4,4,11) and np.isfinite(profile[name]).all()
        edges=profile['bin_edges'];weights=np.diff(edges);late=edges[:-1]>=4096
        agg={k:np.average(profile[k][:,:,:,late].mean(0),weights=weights[late],axis=-1) for k in ['neg_log_alpha','alpha','beta','beta_square','beta_low','beta_high']}
        agg['decay_scale']=1/agg['neg_log_alpha'];aggregates[key]=agg;profiles[key]=profile
        for layer in range(4):
            for head in range(4):
                gate_rows.append(dict(train_context=key[0],seed=key[1],layer=layer+1,head=head+1,decay_only_e_folding_tokens=float(agg['decay_scale'][layer,head]),mean_beta=float(agg['beta'][layer,head]),mean_alpha=float(agg['alpha'][layer,head]),mean_neg_log_alpha=float(agg['neg_log_alpha'][layer,head]),beta_std=float(np.sqrt(max(0,agg['beta_square'][layer,head]-agg['beta'][layer,head]**2))),fraction_beta_below_point1=float(agg['beta_low'][layer,head]),fraction_beta_above_point9=float(agg['beta_high'][layer,head])))
        target=out/'raw'/c['run_name'];target.mkdir(parents=True,exist_ok=True)
        for f in p.iterdir():
            if f.suffix in ('.py','.json','.npz'):shutil.copy2(f,target/f.name)
    assert set(groups)=={(l,s) for l in LENGTHS for s in SEEDS}
    dump_csv(out/'replay_metrics.csv',rows);dump_csv(out/'gate_head_metrics.csv',gate_rows)
    corr=[]
    for layer in range(4):
        for metric in ['beta','decay_scale']:
            for seed in [185,186,'pooled']:
                keys=[(l,s) for l in LENGTHS for s in SEEDS if seed=='pooled' or s==seed]
                x=[k[0] for k in keys]
                y=[float(np.median(aggregates[k][metric][layer])) for k in keys]
                corr.append(dict(layer=layer+1,metric=metric,seed=seed,n_checkpoints=len(keys),spearman_rho=float(spearmanr(x,y).statistic)))
    dump_csv(out/'exploratory_correlations.csv',corr)
    summary=dict(status='finished',seeds=list(SEEDS),query=65536,series=512,profile_series=128,gate_summary_positions=[4097,65536],
        all_parameters_unchanged=True,max_instrumentation_difference=max(m['instrumentation_max_abs_difference'] for m in manifests),
        max_previous_prediction_difference=max(m['previous_endpoint_max_abs_difference'] for m in manifests),
        total_worker_seconds=sum(m['elapsed_seconds'] for m in manifests),results=[],correlations=corr,
        caveats=['Decay-only e-folding scales ignore beta/key-direction overwriting and are not model memory lengths.',
            'Gate summaries use within-head token and series means; head identities across checkpoints need not correspond.',
            'Spearman values are exploratory with four contexts per seed; no independence claim for heads or positions.',
            'Same repeatedly inspected validation cohort; no gate intervention or retraining.'])
    for l in LENGTHS:
        y=np.stack([groups[l,s][0] for s in SEEDS]);d=np.stack([groups[l,s][1] for s in SEEDS])
        for j,w in enumerate(windows):summary['results'].append(dict(train_context=l,window=int(w),mse=float(y[:,j].mean()),seed_mse=y[:,j].tolist(),change_from_full_mse=float(d[:,j].mean()),seed_change=d[:,j].tolist()))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.5))
    for l,color in zip(LENGTHS,COLORS):
        y=np.stack([groups[l,s][0] for s in SEEDS]);d=np.stack([groups[l,s][1] for s in SEEDS])
        for ax,v,x in [(axes[0],y,windows),(axes[1],d[:,:-1],windows[:-1])]:
            ax.plot(x,v.mean(0),color=color,marker='o',label=f'Train {l}');ax.fill_between(x,v.min(0),v.max(0),color=color,alpha=.12)
    axes[0].plot(windows,((ref0['bayes_mean']-ref0['oracle'][:,None])**2).mean(0),color='gray',label='Bayes: visible suffix')
    for ax in axes:
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(windows,['512','1k','2k','4k','8k','16k','32k','64k']);ax.set_xlabel('History replayed from a fresh state');ax.grid(alpha=.2);ax.legend(fontsize=9)
    axes[0].set_ylabel('MSE against true conditional mean');axes[0].set_title('Accuracy at the same 64k query')
    axes[1].set_ylabel('Mean squared prediction difference');axes[1].set_title('Disagreement with the full-64k prediction')
    fig.suptitle('Frozen GDN checkpoints · fixed query · history replay only',fontsize=14)
    fig.text(.5,.015,'Mean and range of two seeds; 512 shared series. Full-history disagreement is exactly zero and omitted on the log axis.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,.94])
    for ext in ['png','pdf']:fig.savefig(out/f'replay.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(15,7.2))
    for layer in range(4):
        for j,(l,color) in enumerate(zip(LENGTHS,COLORS)):
            for seed,offset,marker in [(185,-.10,'o'),(186,.10,'^')]:
                agg=aggregates[l,seed]
                for ax,metric in [(axes[0,layer],'decay_scale'),(axes[1,layer],'beta')]:
                    ax.scatter(j+offset+np.linspace(-.035,.035,4),agg[metric][layer],color=color,marker=marker,s=24,alpha=.85)
        for ax,metric in [(axes[0,layer],'decay_scale'),(axes[1,layer],'beta')]:
            for seed,style in [(185,'-'),(186,'--')]:
                ax.plot(range(4),[np.median(aggregates[l,seed][metric][layer]) for l in LENGTHS],color='gray',ls=style,lw=1,alpha=.6)
            ax.set_xticks(range(4),['512','1k','2k','4k']);ax.set_xlabel('Training context');ax.grid(alpha=.18)
        axes[0,layer].set_yscale('log');axes[0,layer].set_title(f'Layer {layer+1}');axes[1,layer].set_ylim(0,1)
    axes[0,0].set_ylabel('Decay-only e-folding scale (tokens)');axes[1,0].set_ylabel('Mean effective beta')
    fig.suptitle('Gate profiles · each point is one head · circles seed 185, triangles seed 186',fontsize=14)
    fig.text(.5,.015,'Positions 4k–64k; 128 shared series. Gray lines connect within-model head medians. Decay-scale axes vary by layer; these are not memory lengths.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.94])
    for ext in ['png','pdf']:fig.savefig(out/f'gate_heads.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(15,7.2))
    centers=np.sqrt(np.maximum(edges[:-1],1)*edges[1:])
    for layer in range(4):
        for l,color in zip(LENGTHS,COLORS):
            for seed,style in [(185,'-'),(186,'--')]:
                p=profiles[l,seed]
                decay=1/p['neg_log_alpha'][:,layer].mean(0)
                axes[0,layer].plot(centers,np.median(decay,axis=0),color=color,ls=style,label=f'Train {l}' if seed==185 else None)
                axes[1,layer].plot(centers,np.median(p['beta'][:,layer].mean(0),axis=0),color=color,ls=style)
        axes[0,layer].set_title(f'Layer {layer+1}');axes[0,layer].set_yscale('log')
        for ax in axes[:,layer]:ax.set_xscale('log',base=2);ax.set_xlabel('Position in full history');ax.grid(alpha=.2)
        axes[1,layer].set_ylim(0,1)
    axes[0,0].set_ylabel('Median-head decay-only scale');axes[1,0].set_ylabel('Median-head effective beta');axes[0,0].legend(fontsize=8)
    fig.suptitle('Position profiles · solid seed 185, dashed seed 186 · 128 shared series',fontsize=14)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'gate_positions.{ext}',dpi=180)
    plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
