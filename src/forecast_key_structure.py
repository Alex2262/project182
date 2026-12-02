"""Read-only evidence response, key trajectory and truncated-update diagnostics."""
import hashlib,time
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_component_adapt import prepare_data,evaluate,digest_parameters
from forecast_memory_diagnostics import capture,normalized
from forecast_replay_reference import suffix_bayes
from forecast_fixed512_train import save,emit,tokens_at

@torch.no_grad()
def run(c,output,persist=lambda:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+c['soft_limit_seconds'];state=dict(status='starting',config=c,run_name=output.name)
    def update(status,**kw):
        state.update(status=status,elapsed_seconds=time.monotonic()-start,**kw);save(output/'manifest.json',state);persist();emit('key_analysis',run_name=output.name,status=status,**kw)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    for n in c['source_sha256']:(output/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    try:
        states={}
        for label,info in c['checkpoints'].items():
            p=Path(info['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==info['sha256']
            cp=torch.load(p,map_location='cpu',weights_only=False);assert cp['completed_steps']==info['steps'];states[label]=cp['model']
        keys=[f'backbone.layers.{l}.attn.k_proj.weight' for l in range(4)]
        for label,sd in states.items():
            for k in sd:
                if k not in keys and '.attn.a_proj.' not in k:assert torch.equal(sd[k],states['original'][k]),(label,k)
        delta={label:{k:sd[k].double()-states['original'][k].double() for k in keys} for label,sd in states.items() if label!='original'}
        svd={label:{k:torch.linalg.svd(d,full_matrices=False) for k,d in ds.items()} for label,ds in delta.items()}
        geometry=[];direction={};variants={label:sd for label,sd in states.items()}
        for label in ['adapt4096','adapt8192','adapt16384']:
            direction[label]={}
            for l,k in enumerate(keys):
                d=delta[label][k];target=delta['adapt16384'][k];coef=float((d*target).sum()/target.square().sum());direction[label][k]=coef
                singular=svd[label][k][1];energy=singular.square().sum()
                geometry.append(dict(condition=label,layer=l,norm=float(d.norm()),direction_coefficient=coef,direction_explained_fraction=1-float((d-coef*target).square().sum()/d.square().sum()),cosine_to_16k=float((d*target).sum()/(d.norm()*target.norm())),singular_values=singular.tolist(),rank_energy={str(r):float(singular[:r].square().sum()/energy) for r in [1,4,16]}))
                u,s,vh=svd[label][k];assert torch.allclose(u@torch.diag(s)@vh,d,atol=1e-10,rtol=1e-8)
            for rank in [1,4,16]:
                sd=dict(states[label])
                for k in keys:
                    u,s,vh=svd[label][k];sd[k]=(states['original'][k].double()+(u[:,:rank]*s[:rank])@vh[:rank]).float()
                variants[f'{label}_rank{rank}']=sd
            if label!='adapt16384':
                sd=dict(states[label])
                for k in keys:sd[k]=(states['original'][k].double()+direction[label][k]*delta['adapt16384'][k]).float()
                variants[f'{label}_direction16k']=sd
        save(output/'weight_geometry.json',geometry)
        data=prepare_data(c['data_seed'],c['evaluation_series'],c['histories'],c['data'])
        hs=c['histories'];sb=np.stack([suffix_bayes(data['values'],h,512,c['data']['bound'],c['data']['noise_std'],nodes=256) for h in hs],1)
        coarse=np.stack([suffix_bayes(data['values'],h,512,c['data']['bound'],c['data']['noise_std'],nodes=128) for h in hs],1)
        assert np.max(np.abs(sb-coarse))<1e-7
        np.savez_compressed(output/'reference.npz',theta=data['theta'],oracle=data['oracle'],query=data['query'],bayes=data['bayes'],suffix_bayes=sb,histories=hs)
        model=ReferenceForecaster(c['model']).cuda().float().eval();model.requires_grad_(False)
        predictions={};metrics={};shared=[];traces=None;checks=[]
        for label,sd in variants.items():
            update('evaluating',condition=label,completed_variants=len(predictions),total_variants=len(variants))
            model.load_state_dict(sd);before=digest_parameters(model,set(dict(model.named_parameters())))
            p,m,_,_=evaluate(model,data,hs,8,4096,deadline);predictions[label]=p;metrics[label]=m
            if label in states:
                suffix=np.empty_like(p)
                for j,h in enumerate(hs):
                    for i in range(0,len(p),8):
                        y=model(tokens_at(data['values'][i:i+8],h-512,h,'cuda'))
                        suffix[i:i+8,j]=y[:,-1].double().cpu().numpy()
                predictions[label+'_suffix']=suffix
                np.testing.assert_allclose(p[:,0],suffix[:,0],atol=1e-6,rtol=1e-5)
            if label=='original':
                traces,cp=capture(model,data['values'][:4],[16384],4096)
                reference,_,_,_=evaluate(model,{**data,'values':data['values'][:4],'oracle':data['oracle'][:4,[5]],'bayes':data['bayes'][:4,[5]]},[16384],4,4096,deadline)
                np.testing.assert_array_equal(cp,reference)
                checks.append(dict(instrumentation_max_difference=float(np.max(np.abs(cp-reference)))))
            for l,block in enumerate(model.backbone.layers):
                x=traces[l]['x']
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    kr,_=block.attn.k_conv1d(x=block.attn.k_proj(x),cache=None,output_final_state=False)
                    normalized_keys=normalized(kr.reshape(*kr.shape[:2],4,64)).float()
                if label=='original':traces[l]['original_normalized']=normalized_keys
                if label in states:traces[l][label+'_normalized']=normalized_keys
                full_label=label.split('_')[0]
                base=traces[l]['original_normalized'];full=traces[l][full_label+'_normalized']
                for h in range(4):
                    shared.append(dict(condition=label,layer=l,head=h,original_cosine=float((base[:,:,h]*normalized_keys[:,:,h]).sum(-1).mean()),full_adapted_cosine=float((full[:,:,h]*normalized_keys[:,:,h]).sum(-1).mean()),full_adapted_rms=float((full[:,:,h]-normalized_keys[:,:,h]).square().mean().sqrt())))
            after=digest_parameters(model,set(dict(model.named_parameters())));assert before==after
            checks.append(dict(condition=label,parameters_unchanged=True,parameter_sha256=after))
            np.savez_compressed(output/'predictions.npz',**predictions);save(output/'metrics.json',metrics);save(output/'shared_inputs.json',shared);save(output/'checks.json',checks);persist()
        update('finished',completed_variants=len(variants),total_variants=len(variants),quadrature_max_abs=float(np.max(np.abs(sb-coarse))))
        return state
    except Exception as exc:
        update('failed',error=repr(exc));raise
