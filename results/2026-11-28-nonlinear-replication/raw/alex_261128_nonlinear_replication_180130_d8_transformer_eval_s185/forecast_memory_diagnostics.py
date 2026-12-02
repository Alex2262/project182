"""Read-only conditional write-age decomposition and paired branch diagnostics."""
import hashlib,json,time,traceback,inspect
from pathlib import Path
import numpy as np
import torch
from forecast_reference import ReferenceForecaster
from forecast_component_adapt import prepare_data,evaluate,digest_parameters
from forecast_fixed512_train import save,emit,tokens_at

def arr(x):return x.detach().double().cpu().numpy()
def rms(x,dims):return x.float().square().mean(dims).sqrt()
def normalized(x):
    from fla.modules.norm.l2norm import l2norm
    return l2norm(x)

def load_model(path,sha,config,steps):
    p=Path(path);assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    c=torch.load(p,map_location='cpu',weights_only=False);assert c['completed_steps']==steps and c['config']['model']==config
    m=ReferenceForecaster(config).cuda().float().eval();m.load_state_dict(c['model']);m.requires_grad_(False)
    return m

@torch.no_grad()
def capture(model,values,histories,chunk):
    import fla.layers.gated_deltanet as impl
    original=impl.chunk_gated_delta_rule
    traces=[dict(parts=[],inputs=[],states={},reads={}) for _ in range(4)]
    ids={id(b.attn.A_log):i for i,b in enumerate(model.backbone.layers)};pos=[0,0]
    def wrapped(**kw):
        out=original(**kw);l=ids[id(kw['A_log'])];d=traces[l]
        d['parts'].append({k:kw[k].detach().clone() for k in ['q','k','v','g','beta']})
        if pos[1] in histories:
            d['states'][pos[1]]=out[1].detach().clone();d['reads'][pos[1]]=out[0][:,-1].detach().clone()
        return out
    handles=[]
    for l,b in enumerate(model.backbone.layers):
        handles.append(b.attn.a_proj.register_forward_pre_hook(lambda module,args,l=l:traces[l]['inputs'].append(args[0].detach().clone())))
    impl.chunk_gated_delta_rule=wrapped;pred=[];cache=None;last=0
    try:
        for t in histories:
            while last<t:
                stop=min(t,last+chunk);pos[:]=[last,stop]
                y,cache=model(tokens_at(values,last,stop,'cuda'),states=cache,return_state=True);last=stop
            pred.append(arr(y[:,-1]))
    finally:
        impl.chunk_gated_delta_rule=original
        for h in handles:h.remove()
    for d in traces:
        d['tensors']={k:torch.cat([p[k] for p in d['parts']],dim=1) for k in ['q','k','v','g','beta']}
        d['x']=torch.cat(d['inputs'],dim=1);del d['parts'],d['inputs']
    return traces,np.stack(pred,axis=1)

@torch.no_grad()
def decompose(attn,d,queries,series_start,variant,layer):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule.gate import naive_gdn_gate
    x=d['tensors'];rows=[];checks=[]
    def piece(lo,hi,state=None,zero=False):
        if lo==hi:return state
        v=x['v'][:,lo:hi];v=torch.zeros_like(v) if zero else v.contiguous()
        _,s=chunk_gated_delta_rule(q=x['q'][:,lo:hi].contiguous(),k=x['k'][:,lo:hi].contiguous(),v=v,
            g=x['g'][:,lo:hi].contiguous(),beta=x['beta'][:,lo:hi].contiguous(),initial_state=state,
            output_final_state=True,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,state_v_first=True,use_gate_in_kernel=True,A_log=attn.A_log,dt_bias=attn.dt_bias)
        return s
    for t in queries:
        q=normalized(x['q'][:,t-1:t]).squeeze(1).float()/8.
        full=d['states'][t].float();full_read=d['reads'][t].float();sumstate=torch.zeros_like(full);sumread=torch.zeros_like(full_read)
        edges=sorted(set([0,512,2048,8192,min(32768,t),t]));edges=[e for e in edges if e<=t]
        for young,old in zip(edges[:-1],edges[1:]):
            lo,hi=t-old,t-young
            birth=piece(lo,hi);surv=piece(hi,t,birth,True).float();birth=birth.float()
            read=torch.einsum('bhvk,bhk->bhv',surv,q)
            bn=birth.norm(dim=(-2,-1));sn=surv.norm(dim=(-2,-1));rn=read.norm(dim=-1);qn=q.norm(dim=-1)
            future=naive_gdn_gate(x['g'][:,hi:t],attn.A_log,attn.dt_bias).double().sum(1) if hi<t else torch.zeros_like(bn,dtype=torch.float64)
            metrics=dict(birth_state_norm=bn,surviving_state_norm=sn,readout_norm=rn,
                retention=sn/bn.clamp_min(1e-30),query_alignment=rn/(sn*qn).clamp_min(1e-30),
                full_state_norm=full.norm(dim=(-2,-1)),full_readout_norm=full_read.norm(dim=-1),
                scalar_only_log_retention=future)
            metrics={k:arr(v) for k,v in metrics.items()}
            for b in range(len(bn)):
                for h in range(4):rows.append(dict(variant=variant,layer=layer,head=h,series=series_start+b,query=t,age_low=young,age_high=old,**{k:float(v[b,h]) for k,v in metrics.items()}))
            sumstate+=surv;sumread+=read
        state_rel=float((sumstate-full).norm()/full.norm().clamp_min(1e-30));read_rel=float((sumread-full_read).norm()/full_read.norm().clamp_min(1e-30))
        checks.append(dict(variant=variant,layer=layer,series_start=series_start,query=t,state_relative_error=state_rel,readout_relative_error=read_rel,
            state_max_abs=float((sumstate-full).abs().max()),readout_max_abs=float((sumread-full_read).abs().max())))
        assert state_rel<.05 and read_rel<.05,checks[-1]
    return rows,checks

@torch.no_grad()
def geometry(attn,d,series_start,variant,layer):
    from fla.ops.gated_delta_rule.gate import naive_gdn_gate
    x=d['tensors'];k=normalized(x['k']).float();q=normalized(x['q']).float();rows=[]
    for lag in [1,16,128,512,2048,8192,32768]:
        kc=(k[:,lag:]*k[:,:-lag]).sum(-1);qc=(q[:,lag:]*k[:,:-lag]).sum(-1)
        for b in range(len(k)):
            for h in range(4):rows.append(dict(variant=variant,layer=layer,head=h,series=series_start+b,lag=lag,key_cosine=float(kc[b,:,h].mean()),key_squared_cosine=float(kc[b,:,h].square().mean()),query_key_cosine=float(qc[b,:,h].mean()),query_key_squared_cosine=float(qc[b,:,h].square().mean())))
    g=naive_gdn_gate(x['g'],attn.A_log,attn.dt_bias);gates=[]
    for lo,hi in [(0,512),(512,2048),(2048,8192),(8192,16384),(16384,65536)]:
        for b in range(len(k)):
            for h in range(4):gates.append(dict(variant=variant,layer=layer,head=h,series=series_start+b,start=lo,end=hi,
                mean_neg_log_alpha=float(-g[b,lo:hi,h].mean()),mean_alpha=float(g[b,lo:hi,h].exp().mean()),mean_beta=float(x['beta'][b,lo:hi,h].float().sigmoid().mean())))
    return rows,gates

@torch.no_grad()
def shared_inputs(parent,adapted,d,series_start,input_variant,layer):
    from fla.ops.gated_delta_rule.gate import naive_gdn_gate
    x=d['x'];ks=[];gs=[]
    for attn in [parent,adapted]:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            kr,_=attn.k_conv1d(x=attn.k_proj(x),cache=None,output_final_state=False)
            k=normalized(kr.reshape(*kr.shape[:2],4,64));raw=attn.a_proj(x)
        ks.append(k.float());gs.append(-naive_gdn_gate(raw,attn.A_log,attn.dt_bias).float())
    cosine=(ks[0]*ks[1]).sum(-1);rows=[]
    own=ks[0] if input_variant=='original' else ks[1]
    check=float((own-normalized(d['tensors']['k']).float()).square().mean().sqrt())
    assert check<.005,check
    for b in range(len(x)):
        for h in range(4):rows.append(dict(input_variant=input_variant,layer=layer,head=h,series=series_start+b,
            key_cosine=float(cosine[b,:,h].mean()),key_rms_change=float((ks[1][b,:,h]-ks[0][b,:,h]).square().mean().sqrt()),
            old_mean_decay=float(gs[0][b,:,h].mean()),new_mean_decay=float(gs[1][b,:,h].mean()),own_key_reconstruction_rms=check))
    return rows

@torch.no_grad()
def run(config,output,persist=lambda:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.monotonic();deadline=started+config['soft_limit_seconds']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    torch.manual_seed(config['seed']);state=dict(status='starting',config=config,run_name=output.name,completed_trace_series=0)
    def update(status,**kw):
        state.update(status=status,elapsed_seconds=time.monotonic()-started,**kw);save(output/'manifest.json',state);persist();emit('diagnostic_progress',run_name=output.name,status=status,**kw)
    for name in config['source_sha256']:(output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    update('loading')
    try:
        original=load_model(config['original_path'],config['original_sha256'],config['model'],2500)
        adapted=load_model(config['adapted_path'],config['adapted_sha256'],config['model'],1000)
        od={k:v.detach().clone() for k,v in original.state_dict().items()};ad={k:v.detach().clone() for k,v in adapted.state_dict().items()}
        changed=[k for k in od if not torch.equal(od[k],ad[k])]
        expected=[k for k in od if '.attn.k_proj.' in k or '.attn.a_proj.' in k];assert sorted(changed)==sorted(expected)
        state['changed_parameter_names']=changed
        before=[digest_parameters(m,set(dict(m.named_parameters()))) for m in [original,adapted]]
        data=prepare_data(config['data_seed'],config['evaluation_series'],config['histories'],config['data'])
        np.savez_compressed(output/'reference.npz',theta=data['theta'],query=data['query'],oracle=data['oracle'],bayes=data['bayes'],histories=config['histories'])
        predictions={};metrics={}
        for condition in ['original','adapted','adapted_k_original_a','original_k_adapted_a']:
            update('evaluation',condition=condition)
            if condition=='original':m=original
            elif condition=='adapted':m=adapted
            else:
                m=ReferenceForecaster(config['model']).cuda().float().eval();m.requires_grad_(False)
                hybrid={k:(od[k] if ('.attn.a_proj.' in k if condition=='adapted_k_original_a' else '.attn.k_proj.' in k) else ad[k]) for k in ad}
                m.load_state_dict(hybrid)
            predictions[condition],metrics[condition],_,_=evaluate(m,data,config['histories'],8,4096,deadline)
            if condition not in ['original','adapted']:del m
            np.savez_compressed(output/'predictions.npz',**predictions);save(output/'metrics.json',metrics);persist()
        rows=[];checks=[];geoms=[];gates=[];shared=[];queries=config['trace_queries']
        for i in range(0,config['trace_series'],config['trace_batch']):
            if time.monotonic()>deadline:raise TimeoutError('Approved diagnostic time limit')
            end=min(i+config['trace_batch'],config['trace_series'])
            for variant,m in [('original',original),('adapted',adapted)]:
                update('tracing',variant=variant,trace_batch_start=i)
                subset={k:(v[i:end] if isinstance(v,np.ndarray) and v.ndim and len(v)==config['evaluation_series'] else v) for k,v in data.items()}
                ordinary,_,_,_=evaluate(m,subset,config['histories'],end-i,4096,deadline)
                traces,p=capture(m,data['values'][i:end],config['histories'],4096)
                difference=float(np.max(np.abs(p-ordinary)))
                assert difference<1e-5,difference
                checks.append(dict(variant=variant,series_start=i,instrumentation_prediction_max_abs=difference))
                for l,d in enumerate(traces):
                    r,c=decompose(m.backbone.layers[l].attn,d,queries,i,variant,l);rows+=r;checks+=c
                    g,a=geometry(m.backbone.layers[l].attn,d,i,variant,l);geoms+=g;gates+=a
                    shared+=shared_inputs(original.backbone.layers[l].attn,adapted.backbone.layers[l].attn,d,i,variant,l)
                del traces,p;torch.cuda.empty_cache()
            for name,obj in [('write_age',rows),('checks',checks),('geometry',geoms),('gates',gates),('shared_inputs',shared)]:save(output/f'{name}.json',obj)
            update('trace_batch_complete',completed_trace_series=end)
        after=[digest_parameters(m,set(dict(m.named_parameters()))) for m in [original,adapted]];assert before==after
        state.update(parameter_sha256_before=before,parameter_sha256_after=after,cohort_sha256=data['cohort_sha256'],metrics=metrics)
        update('finished');return state
    except Exception as exc:
        state['error']=repr(exc);state['traceback']=traceback.format_exc();update('failed');raise
