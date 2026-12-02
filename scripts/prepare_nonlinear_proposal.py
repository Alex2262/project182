"""Save a non-launchable proposal and summarize completed CPU-only Bayes checks."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/2026-11-25-nonlinear-bayes-check'

def main():
    rows=[];samples={};summary=[]
    for d in (8,32):
        samples[d]={}
        for cohort in ('primary','replication'):
            rows += [dict(cohort=cohort,**r) for r in json.loads((OUT/cohort/'metrics.json').read_text()) if r['dimension']==d]
            with np.load(OUT/cohort/f'd{d}_reference.npz',allow_pickle=False) as z:
                for k in ('squared_error','posterior_risk','effective_dimension'):samples[d].setdefault(k,[]).append(z[k])
                x=z['lengths']
        samples[d]={k:np.concatenate(v,axis=0) for k,v in samples[d].items()}
        for j,h in enumerate(x):
            row=dict(dimension=d,history=int(h),series=1024)
            for k,a in samples[d].items():
                row[k+'_mean']=float(a[:,j].mean());row[k+'_se']=float(a[:,j].std(ddof=1)/np.sqrt(len(a)))
            summary.append(row)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (OUT/'cohort_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(9,5.5))
    for d,color in ((8,'tab:blue'),(32,'tab:orange')):
        a=samples[d]['squared_error'];mean=a.mean(0);se=a.std(0,ddof=1)/np.sqrt(len(a))
        ax.errorbar(x,mean,yerr=1.96*se,color=color,marker='o',capsize=3,label=f'{d} features: measured Bayes MSE')
        ax.plot(x,samples[d]['posterior_risk'].mean(0),color=color,ls='--',alpha=.75,label=f'{d} features: mean posterior risk')
    ax.axvline(512,color='gray',ls=':',label='Proposed training history')
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(x,['64','128','256','512','1k','2k','4k','8k','16k','32k','64k'])
    ax.set_xlabel('Observed history');ax.set_ylabel('Error against true nonlinear conditional mean');ax.grid(alpha=.2);ax.legend(fontsize=9)
    ax.set_title('Bayes benefits from longer histories in both nonlinear tasks')
    fig.text(.5,.015,'1,024 series from two independent cohorts. Bars: ±1.96 standard errors across series.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1])
    for suffix in ('png','pdf'):fig.savefig(OUT/f'bayes_history.{suffix}',dpi=180)
    plt.close(fig)
    parent=json.loads((ROOT/'results/2026-11-25-fixed512-baseline-three-seeds/resolved_plan.json').read_text())['configs'][0]
    configs=[];(OUT/'proposed_configs').mkdir(exist_ok=True)
    for d in (8,32):
        for family in ('transformer_nope','gated_deltanet'):
            for seed in (185,186,187):
                model=dict(parent['model'],family=family)
                tr=dict(parent['training']);tr.pop('data_seed',None);tr.pop('expected_training_data_sha256',None)
                tr.update(seed=seed,effective_data_seed=410300000+100000*(seed-185),sampler='fourier_transition_fixed_blocks_256_v1')
                ev={k:parent['evaluation'][k] for k in ('origins','policies','window','series','during_training_every','batch_size')}
                ev.update(seed=920100000,confirmation_set_opened=False,metric='MSE versus w^T phi(y_t)',bayes_reference='exact_full_history_Gaussian_posterior',suffix_bayes_reference=None)
                key=f'nonlinear_d{d}_{family}_s{seed}'
                c=dict(proposal_id=key,status='proposed_not_launched',model=model,
                    data=dict(family='fourier_transition_ar',dimension=d,period=8.,harmonics=list(range(1,d//2+1)),feature_order='interleaved_cos_sin',feature_scale=float(np.sqrt(2/d)),weights_prior='iid_standard_normal_per_series',noise_std=.5,initial_value=0.,input='(y[t-1],y[t])',target='y[t+1]',loss='noisy_target_MSE_all_512_positions',data_source='src/forecast_nonlinear_data.py',weight_rng_rule='first d of 32 normals per series',seed_rule='effective_data_seed + block_index; 256 series per block'),training=tr,evaluation=ev,
                    runtime=dict(modal_profile='alexander-tian',gpu='H100',cpu=4,memory_mib=16384,timeout_seconds=2700,train_soft_limit_seconds=2160,work_soft_limit_seconds=2600,retries=0,versions={'torch':'2.10.0+cu128','transformers':'5.6.2','fla-core':'0.6.0','triton':'3.7.1','numpy':'2.2.6'},tf32=False),wandb=parent['wandb'])
                assert tr['steps']*tr['tokens_per_step']==327680000
                assert tr['batch_size']==tr['microbatch_size']*tr['gradient_accumulation_steps']==256
                (OUT/'proposed_configs'/f'{key}.json').write_text(json.dumps(c,indent=2)+'\n');configs.append(c)
    plan=dict(status='proposed_not_launched',launch_authorized=False,run_count=12,max_concurrent_runs=10,training_adapter_status='Requires connecting the nonlinear generator and reference to the fixed-512 trainer before launch',run_name_template='alex_YYMMDD_nonlinear_d{dimension}_{family}_s{seed}_{timestamp}',task_source_sha256=hashlib.sha256((ROOT/'src/forecast_nonlinear_data.py').read_bytes()).hexdigest(),configs=configs)
    (OUT/'proposed_runs.json').write_text(json.dumps(plan,indent=2)+'\n')
    for d in (8,32):
        selected={r['history']:r for r in summary if r['dimension']==d}
        print('dimension',d,'MSE at 512/16k/64k',[selected[h]['squared_error_mean'] for h in (512,16384,65536)],'512_to_16k_gain',selected[512]['squared_error_mean']/selected[16384]['squared_error_mean'],'effective_dimension512',selected[512]['effective_dimension_mean'])

if __name__=='__main__':main()
