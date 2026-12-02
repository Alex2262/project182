"""Aggregate the frozen baseline across three seeds and extend GDN to 64k."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batch',required=True);args=parser.parse_args()
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch
    plan=json.loads((control/'resolved_plan.json').read_text())
    out=ROOT/'results/2026-11-25-fixed512-baseline-three-seeds';out.mkdir(exist_ok=True)
    old_tf=ROOT/'results/2026-11-25-transformer-fixed512-refine/raw/alex_261125_tf512_refine_165100_r05_b256_lr0.0001_s185'
    old_gdn=ROOT/'results/2026-11-25-gdn-fixed512/raw'
    old_gdn_paths=[old_gdn/n for n in ('alex_261125_gdn512_lr_170042_r05_b256_lr0.0001_s185','alex_261125_gdn512_lr_170042_r06_b256_lr0.0001_s186')]
    bases=[old_tf,*old_gdn_paths]+[control/'artifacts'/c['run_name'] for c in plan['configs'] if c['kind']=='training']
    extensions={c['training']['seed']:control/'artifacts'/c['run_name'] for c in plan['configs'] if c['kind']=='evaluation_only'}
    records=[];series={};refs={};hashes={};sources=[]
    def load(path):
        m=json.loads((path/'manifest.json').read_text());assert m['status']=='finished'
        with np.load(path/'predictions_step_2500.npz',allow_pickle=False) as z:
            pred=z['prediction'];lengths=z['origins'];np.testing.assert_array_equal(z['policies'],['full','window512'])
        with np.load(path/'reference.npz',allow_pickle=False) as z:ref={k:z[k] for k in z.files}
        assert pred.shape==(512,len(lengths),2) and np.isfinite(pred).all()
        np.testing.assert_array_equal(pred[:,0,0],pred[:,0,1])
        target=out/'raw'/path.name;target.mkdir(parents=True,exist_ok=True)
        for f in path.iterdir():
            if f.suffix in ('.json','.npz','.py'):shutil.copy2(f,target/f.name)
        sources.append(dict(run=path.name,kind=m.get('kind','training'),source=str(path.relative_to(ROOT))))
        return m,pred,lengths,ref
    for path in bases:
        m,pred,lengths,ref=load(path);c=m['config'];family=c['model']['family'];seed=c['training']['seed']
        assert c['training']['learning_rate']==1e-4 and c['training']['batch_size']==256 and c['training']['lengths']==[512]
        assert m['training_positions']==327680000 and m['completed_steps']==2500
        hashes.setdefault(seed,set()).add(m['training_data_sha256'])
        if family=='gated_deltanet':
            em,ep,el,er=load(extensions[seed])
            assert em['checkpoint_sha256']==m['checkpoints']['2500']
            np.testing.assert_array_equal(ep[:,0],pred[:,0])
            np.testing.assert_array_equal(er['theta'],ref['theta'])
            pred=np.concatenate([pred,ep[:,1:]],axis=1);lengths=np.concatenate([lengths,el[1:]])
            for key in ('latent_mean','bayes_mean','window_bayes_mean'):
                ref[key]=np.concatenate([ref[key],er[key][:,1:]],axis=1)
        if family in refs:
            np.testing.assert_array_equal(ref['latent_mean'],refs[family]['latent_mean'])
            for k in ('bayes_mean','window_bayes_mean'):np.testing.assert_allclose(ref[k],refs[family][k],rtol=0,atol=1e-12)
        refs[family]=ref
        errors=(pred-ref['latent_mean'][:,:,None])**2
        series[family,seed]=(lengths,errors.mean(0))
        for j,length in enumerate(lengths):
            for k,policy in enumerate(('full','window512')):
                records.append(dict(family=family,seed=seed,history=int(length),policy=policy,mse=float(errors[:,j,k].mean())))
    assert all(len(h)==1 for h in hashes.values()) and len(hashes)==3
    np.testing.assert_array_equal(refs['transformer_nope']['latent_mean'],refs['gated_deltanet']['latent_mean'][:,:6])
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    grouped={}
    for family in ('transformer_nope','gated_deltanet'):
        x=series[family,185][0];y=np.stack([series[family,seed][1] for seed in (185,186,187)])
        grouped[family]=(x,y)
    summary=dict(seeds=[185,186,187],training_positions_per_run=327680000,validation_series=512,confirmation_set_opened=False,
        training_data_sha256_by_seed={str(k):next(iter(v)) for k,v in hashes.items()},sources=sources,results={})
    for family,(x,y) in grouped.items():
        summary['results'][family]=[dict(history=int(t),full_mean=float(y[:,j,0].mean()),full_seed_values=y[:,j,0].tolist(),window_mean=float(y[:,j,1].mean()),window_seed_values=y[:,j,1].tolist()) for j,t in enumerate(x)]
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');shutil.copy2(control/'resolved_plan.json',out/'resolved_plan.json')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,5.8))
    for family,color,label in [('transformer_nope','tab:blue','Transformer'),('gated_deltanet','tab:orange','GDN')]:
        x,y=grouped[family]
        for k,style,policy in [(0,'-','full history'),(1,'--','latest 512')]:
            ax.plot(x,y[:,:,k].mean(0),color=color,ls=style,marker='o',label=f'{label}: {policy}')
            if k==0:ax.fill_between(x,y[:,:,k].min(0),y[:,:,k].max(0),color=color,alpha=.12)
    ref=refs['gated_deltanet'];x=grouped['gated_deltanet'][0]
    for key,style,policy in [('bayes_mean','-','full history'),('window_bayes_mean','--','latest 512')]:
        ax.plot(x,((ref[key]-ref['latent_mean'])**2).mean(0),color='gray',ls=style,label=f'Bayes: {policy}')
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(x,['512','1k','2k','4k','8k','16k','32k','64k'])
    ax.set_xlabel('Observed history at evaluation');ax.set_ylabel('MSE against oracle conditional mean');ax.grid(alpha=.2);ax.legend(fontsize=9)
    ax.set_title('Fixed baseline · 4×256 · train context 512 · batch 256 · peak LR 1e-4')
    fig.text(.5,.015,'Means of 3 seeds; shading spans seeds. Same 512 validation series. Transformer evaluated through 16k.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1])
    for suffix in ('png','pdf'):fig.savefig(out/f'history.{suffix}',dpi=180)
    plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='sources'},indent=2))

if __name__=='__main__':main()
