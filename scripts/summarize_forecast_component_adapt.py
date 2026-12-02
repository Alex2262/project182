"""Verified paired comparisons of brief GDN component adaptations."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
ARMS=['query','memory_output','final_mlp','update_gates','full']
SEEDS=[185,186,188,189,190]
STEPS=[0,25,50,100,250]
LABEL={'query':'Query only','memory_output':'Memory-output processing','final_mlp':'Final MLP only','update_gates':'Memory-update gates','full':'Full fine-tuning'}
COLORS={'query':'#0072B2','memory_output':'#E69F00','final_mlp':'#009E73','update_gates':'#CC79A7','full':'#D55E00'}
HL={512:'512',1024:'1k',2048:'2k',4096:'4k',8192:'8k',16384:'16k',32768:'32k',65536:'64k'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/a.batch
    plan=json.loads((control/'resolved_plan.json').read_text());out=ROOT/'results/2026-11-26-gdn-component-adaptation';out.mkdir(exist_ok=True)
    data={};native={};validation={};rows=[];pairs=[];checks=[];losses={};ref=None;vref=None
    for c in plan['configs']:
        base=control/'artifacts'/c['run_name'];m=json.loads((base/'manifest.json').read_text())
        assert m['status']=='finished' and m['completed_steps']==250
        assert m['frozen_parameter_sha256_before']==m['frozen_parameter_sha256_after']
        assert m['trainable_parameter_sha256_before']!=m['trainable_parameter_sha256_after']
        assert m['training_positions']==32768000 and m['series_consumed']==4000
        arm=c['arm'];seed=c['training']['seed'];p=dict(np.load(base/'test_reference.npz'));v=dict(np.load(base/'validation_reference.npz'))
        if ref is None:ref=p;vref=v
        else:
            for k in ['theta','query','bayes','oracle','histories']:
                np.testing.assert_array_equal(ref[k],p[k]);np.testing.assert_array_equal(vref[k],v[k])
        hs=p['histories'];pred=np.load(base/'test_step_250.npz')['prediction'];initial=np.load(base/'test_step_0.npz')['prediction']
        assert np.isfinite(pred).all() and pred.shape==(2048,8)
        if seed in native:np.testing.assert_allclose(native[seed],initial,atol=1e-6,rtol=1e-6)
        else:native[seed]=initial
        er=(pred-p['oracle'])**2;distance=(pred-p['bayes'])**2;initial_er=(initial-p['oracle'])**2
        data[arm,seed]=dict(prediction=pred,error=er,bayes_distance=distance,params=m['trainable_parameters'])
        history=json.loads((base/'training.json').read_text());assert len(history)==250
        losses[arm,seed]=history
        validation[arm,seed]=[]
        for step in STEPS:
            predv=np.load(base/f'validation_step_{step}.npz')['prediction']
            ev=(predv-v['oracle'])**2;dv=(predv-v['bayes'])**2
            validation[arm,seed].append(ev.mean(0))
            for j,t in enumerate(hs):rows.append(dict(arm=arm,seed=seed,cohort='validation',step=step,history=int(t),oracle_mse=float(ev[:,j].mean()),bayes_distance=float(dv[:,j].mean())))
        for step,pp in [(0,initial),(250,pred)]:
            for j,t in enumerate(hs):rows.append(dict(arm=arm,seed=seed,cohort='test',step=step,history=int(t),oracle_mse=float(np.mean((pp[:,j]-p['oracle'][:,j])**2)),bayes_distance=float(np.mean((pp[:,j]-p['bayes'][:,j])**2))))
        ix=np.random.default_rng(c['adapt_eval']['bootstrap_seed']).integers(0,len(pred),(2000,len(pred)))
        for t in [512,8192,16384,65536]:
            j=list(hs).index(t);ratio=er[:,j][ix].mean(1)/initial_er[:,j][ix].mean(1)
            improvement=(initial_er[:,j]-er[:,j])[ix].mean(1)
            pairs.append(dict(arm=arm,seed=seed,history=t,native_mse=float(initial_er[:,j].mean()),adapted_mse=float(er[:,j].mean()),
                adapted_native_ratio=float(er[:,j].mean()/initial_er[:,j].mean()),ratio_ci95=np.quantile(ratio,[.025,.975]).tolist(),
                improvement_ci95=np.quantile(improvement,[.025,.975]).tolist()))
        memory=m['memory_checks']
        if arm in ['query','memory_output','final_mlp']:
            assert set(memory)=={'25','50','100','250'}
            assert all(all(x['layers_bitwise_equal']) for ls in memory.values() for x in ls)
        if arm=='update_gates':assert all(all(x['layers_bitwise_equal'][:3]) for ls in memory.values() for x in ls)
        checks.append(dict(arm=arm,seed=seed,trainable_parameters=m['trainable_parameters'],trainable_names=m['trainable_names'],
            frozen_parameters_verified=True,memory_checks=memory,training_data_sha256=m['training_data_sha256'],
            test_cohort_sha256=m['test_cohort_sha256'],validation_cohort_sha256=m['validation_cohort_sha256'],
            elapsed_seconds=m['elapsed_seconds'],wandb_url=m.get('wandb_url')))
        dst=out/'raw'/c['run_name'];dst.mkdir(parents=True,exist_ok=True)
        for f in base.iterdir():
            if f.is_file() and not f.name.endswith('.download'):shutil.copy2(f,dst/f.name)
    assert set(data)=={(arm,s) for arm in ARMS for s in SEEDS}
    assert len({x['training_data_sha256'] for x in checks})==1
    assert len({x['test_cohort_sha256'] for x in checks})==1
    assert len({x['validation_cohort_sha256'] for x in checks})==1
    baseline=np.stack([((native[s]-ref['oracle'])**2).mean(0) for s in SEEDS]);bayes=((ref['bayes']-ref['oracle'])**2).mean(0)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def savefig(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=170,bbox_inches='tight')
        plt.close(fig)
    def decorate(ax):
        ax.set_xscale('log',base=2);ax.set_xticks(hs,[HL[int(t)] for t in hs],rotation=30);ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
        ax.set_xlabel('Observed history at evaluation');ax.set_ylabel('MSE against true conditional mean')
    fig,ax=plt.subplots(figsize=(11.7,6.7))
    ax.plot(hs,baseline.mean(0),'k--',lw=2,label='Original 512-trained GDN')
    for arm in ARMS:
        x=np.stack([data[arm,s]['error'].mean(0) for s in SEEDS]);ax.plot(hs,x.mean(0),'o-',color=COLORS[arm],lw=2,label=LABEL[arm],ms=4)
        ax.fill_between(hs,x.min(0),x.max(0),color=COLORS[arm],alpha=.07)
    ax.plot(hs,bayes,':',color='#777777',lw=2,label='Bayes')
    ax.axvline(8192,color='#999999',ls=':',lw=1)
    decorate(ax);ax.set_title('Brief adaptation of 512-trained GDN · 250 steps on 8k histories',pad=16)
    ax.legend(ncol=2,fontsize=10,loc='best')
    fig.text(.5,.015,'Five model seeds; shading spans seeds. Same 2,048 fresh test series. Vertical line marks adaptation history.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.04,1,1));savefig(fig,'adaptation_history_mean')
    fig,axes=plt.subplots(2,3,figsize=(16,9),sharex=True,sharey=True)
    for ax,s in zip(axes.flat,SEEDS):
        ax.plot(hs,((native[s]-ref['oracle'])**2).mean(0),'k--',lw=2,label='Original GDN')
        for arm in ARMS:ax.plot(hs,data[arm,s]['error'].mean(0),'o-',ms=3,color=COLORS[arm],label=LABEL[arm])
        ax.plot(hs,bayes,':',color='#777777',lw=2,label='Bayes');ax.axvline(8192,color='#aaa',ls=':',lw=1)
        decorate(ax);ax.tick_params(labelbottom=True);ax.set_title(f'Seed {s}')
    handles,labels=axes.flat[0].get_legend_handles_labels();axes.flat[-1].axis('off');axes.flat[-1].legend(handles,labels,loc='center',frameon=False,fontsize=12)
    fig.suptitle('Component adaptation · all five seeds · fixed 250-step endpoints',fontsize=17)
    fig.tight_layout(rect=(0,.04,1,.95));fig.text(.5,.012,'Same 2,048 fresh test series; lower is better. Dashed black = parent checkpoint; dotted gray = Bayes.',ha='center')
    savefig(fig,'adaptation_history_all_seeds')
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharex=True)
    for ax,t in zip(axes,[8192,65536]):
        j=list(hs).index(t)
        for arm in ARMS:
            x=np.array([np.array(validation[arm,s])[:,j] for s in SEEDS])
            ax.plot(STEPS,x.mean(0),'o-',color=COLORS[arm],lw=2,label=LABEL[arm]);ax.fill_between(STEPS,x.min(0),x.max(0),color=COLORS[arm],alpha=.08)
        ax.set_yscale('log');ax.set_xticks(STEPS);ax.set_xlabel('Adaptation optimizer steps');ax.set_ylabel('MSE against true conditional mean');ax.grid(alpha=.2);ax.set_title(f'Evaluated at {HL[t]} history')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.93),fontsize=10)
    fig.suptitle('How quickly does each adaptation help?',fontsize=17,y=1.01);fig.tight_layout(rect=(0,.055,1,.80))
    fig.text(.5,.01,'Mean and min/max over five seeds on 512 validation series; final test comparisons use 2,048 separate series.',ha='center',fontsize=10)
    savefig(fig,'adaptation_progress')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,t in zip(axes,[512,65536]):
        j=list(hs).index(t)
        for ai,arm in enumerate(ARMS):
            vals=np.array([data[arm,s]['error'][:,j].mean()/((native[s][:,j]-ref['oracle'][:,j])**2).mean() for s in SEEDS])
            ax.scatter(ai+np.linspace(-.13,.13,5),vals,color=COLORS[arm],s=35)
            ax.plot([ai-.22,ai+.22],[vals.mean()]*2,color=COLORS[arm],lw=3)
        ax.axhline(1,color='#333',ls='--');ax.set_yscale('log');ax.set_xticks(range(5),[LABEL[x] for x in ARMS],rotation=25,ha='right')
        ax.set_title(f'{HL[t]} test history');ax.set_ylabel('Adapted MSE / parent MSE');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Improvement and short-history trade-offs · each dot is one model seed',fontsize=15);fig.tight_layout();savefig(fig,'seed_error_ratios')
    fig,ax=plt.subplots(figsize=(10,5))
    for arm in ARMS:
        xx=np.array([[np.mean([row['loss'] for row in losses[arm,s][i:i+10]]) for i in range(0,250,10)] for s in SEEDS])
        ax.plot(np.arange(5.5,251,10),xx.mean(0),color=COLORS[arm],label=LABEL[arm]);ax.fill_between(np.arange(5.5,251,10),xx.min(0),xx.max(0),color=COLORS[arm],alpha=.08)
    ax.axhline(.25,ls=':',color='#777',label='Innovation variance');ax.set_xlabel('Adaptation step (10-step bins)');ax.set_ylabel('Noisy-target training MSE');ax.set_title('Adaptation training losses');ax.legend(fontsize=9);ax.grid(alpha=.2);fig.tight_layout();savefig(fig,'training_curves')
    aggregate=[]
    for arm in ARMS:
        for j,t in enumerate(hs):
            mse=np.mean([data[arm,s]['error'][:,j].mean() for s in SEEDS]);base=baseline[:,j].mean()
            aggregate.append(dict(arm=arm,history=int(t),mean_mse=float(mse),parent_mean_mse=float(base),reduction=float(1-mse/base),
                mean_bayes_distance=float(np.mean([data[arm,s]['bayes_distance'][:,j].mean() for s in SEEDS])),bayes_mse=float(bayes[j])))
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'aggregate.csv').open('w') as f:w=csv.DictWriter(f,list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    summary=dict(status='finished',batch=a.batch,aggregate=aggregate,paired_results=pairs,verification=checks,
        primary_endpoint=250,bootstrap='2,000 paired resamples of test series within each seed; conditional on trained checkpoints; not a training-seed confidence interval')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    rows64=[x for x in aggregate if x['history']==65536]
    text='''# Brief component adaptation of 512-trained GDN

Five adaptation scopes x seeds 185/186/188/189/190. All parents have four layers, width 256, 2,500 base steps, fixed 512 histories and 327.68M base positions. Every arm receives the same 250 updates, 16 independent 8,192-transition series per update, 4 microbatches of 4, and 32.768M added positions. No resets or LoRA.

Fresh Adam (0.9,0.999), epsilon 1e-8, no weight decay, clip norm 1; peak LR 3e-5, 10-step warmup from 3e-6, cosine decay to 3e-6. No optimizer moments inherited. All-position noisy next-observation MSE, with no Bayes training targets. Shared adaptation stream seed 94030003; training data digests match all 25 runs.

Scopes: final-layer query projection only; final-layer g_proj/o_norm/o_proj; final-layer MLP only (norms frozen); final-layer a_proj/A_log/dt_bias/b_proj; full model. The scalar head is frozen in the four targeted arms. Recurrent matrices at eight histories, on the same first eight validation series, are verified bitwise unchanged at updates 25/50/100/250 for query/output-processing/MLP arms; lower three layers remain unchanged for update-gate arms. This does not claim query-convolution caches are unchanged. Exact parameter names and counts are in manifests and verification.json.

Validation at updates 0/25/50/100/250 uses 512 fresh series, seed 93040001. Primary final test is predeclared step 250 on 2,048 separate series, seed 93040003; parent predictions are evaluated on the identical final test series. No test-based checkpoint or learning-rate selection. Histories are 512/1k/2k/4k/8k/16k/32k/64k. 16k-64k exceed the adaptation history. Bootstrap intervals use paired test-series resampling within each checkpoint and do not include training-seed uncertainty.

These are equal-data/equal-step intervention comparisons with unequal parameter counts and potentially different optimization difficulty. A successful targeted repair identifies a sufficient repair location, not necessarily the original cause of error. Without a reset/short-context continuation control, improvements cannot be attributed exclusively to longer-history exposure rather than additional training.

## Final 64k test results

| Adaptation | Mean MSE | Reduction from parent mean |
|---|---:|---:|
'''
    for x in rows64:text+=f"| {LABEL[x['arm']]} | {x['mean_mse']:.6g} | {100*x['reduction']:.1f}% |\n"
    text+='''
Main plots are adaptation_history_mean, adaptation_history_all_seeds and adaptation_progress. Supporting plots show seed-level error ratios and training losses. Raw predictions, references, logs, source snapshots and configuration are in raw/. Model/optimizer checkpoints remain on the personal Modal volume under forecast_reference_train/<run>/state_step_<step>.pt.

Reproduction: fetch with scripts/fetch_forecast_component_adapt.py --batch '''+a.batch+''' then run scripts/summarize_forecast_component_adapt.py with the same --batch argument (NumPy and Matplotlib required).
'''
    (out/'README.md').write_text(text)
    print(json.dumps(dict(output=str(out),results64k=rows64,parameters={arm:data[arm,185]['params'] for arm in ARMS},total_worker_hours=sum(x['elapsed_seconds'] for x in checks)/3600),indent=2))

if __name__=='__main__':main()
