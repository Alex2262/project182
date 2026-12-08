"""Frozen-head beta schedules selected using label-free alpha survival measurements."""
import gc
import hashlib
import json
import time
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def rescale_beta_logits(raw, scale):
    """Return FP32 logits for scale * sigmoid(raw); keep unscaled entries exact."""
    r = raw.float()
    logp = F.logsigmoid(r) + scale.log()
    changed = logp - torch.log(-torch.expm1(logp))
    return torch.where(scale < 1, changed, r)


class BetaSchedule(AbstractContextManager):
    def __init__(self, model, heads, mode, turn_on):
        self.model, self.heads, self.mode, self.turn_on = model, heads, mode, turn_on
        self.positions = [0] * len(model.backbone.layers)
        self.handles = []
        self.masks = {}

    def reset(self):
        self.positions = [0] * len(self.model.backbone.layers)

    def __enter__(self):
        for layer, block in enumerate(self.model.backbone.layers):
            def hook(module, args, raw, layer=layer):
                start = self.positions[layer]
                self.positions[layer] += raw.shape[1]
                if self.mode == 'none' or not self.heads[layer] or start + raw.shape[1] <= self.turn_on:
                    return raw
                key = (layer, raw.device)
                if key not in self.masks:
                    mask = torch.zeros(raw.shape[-1], dtype=torch.bool, device=raw.device)
                    mask[self.heads[layer]] = True
                    self.masks[key] = mask
                positions = torch.arange(start + 1, start + raw.shape[1] + 1, device=raw.device, dtype=torch.float32)
                if self.mode == 'inverse_time':
                    factor = (self.turn_on / positions).clamp(max=1.)
                elif self.mode == 'constant':
                    factor = torch.where(positions > self.turn_on, .5, 1.)
                else:
                    raise ValueError(self.mode)
                scale = torch.where(self.masks[key][None, None, :], factor[None, :, None], 1.)
                return rescale_beta_logits(raw, scale)
            self.handles.append(block.attn.b_proj.register_forward_hook(hook))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def alpha_half_lives(log_alpha, writes, threshold):
    """First norm-halving time for each write; unobserved crossings are censored."""
    n, length, heads = log_alpha.shape
    measured, censored = [], []
    for write in writes:
        # A write at transition t is subsequently multiplied by alpha[t+1:].
        future = np.cumsum(log_alpha[:, write:, :], axis=1, dtype=np.float64)
        crosses = future <= -np.log(2.)
        seen = crosses.any(axis=1)
        first = np.argmax(crosses, axis=1) + 1
        measured.append(np.where(seen, first, length - write + 1))
        censored.append(~seen)
    life = np.stack(measured, axis=1)
    right = np.stack(censored, axis=1)
    median = np.median(life, axis=(0, 1))
    # Selection needs only survival through threshold, so it remains identified
    # even when the eventual half-life is right-censored.
    assert all(length - w >= threshold for w in writes)
    return dict(median_half_life_lower_bound=median.tolist(),
                censored_fraction=right.mean(axis=(0, 1)).tolist(),
                selected_heads=np.flatnonzero(median > threshold).tolist(),
                half_lives=life.tolist())


@torch.no_grad()
def profile(model, config, deadline):
    from forecast_data import sample_streams
    from forecast_eval_stream import predict_batch
    from fla.ops.gated_delta_rule.gate import naive_gdn_gate
    c = config['calibration']; d = config['comparison_protocol']['data']
    data = sample_streams(c['seed'], c['series'], c['history'], d['bound'], d['noise_std'])
    values = torch.from_numpy(data['values'].astype(np.float32)).cuda()
    records = [[] for _ in model.backbone.layers]; handles = []
    for layer, block in enumerate(model.backbone.layers):
        attn = block.attn
        def hook(module, args, raw, layer=layer, attn=attn):
            records[layer].append(naive_gdn_gate(raw, attn.A_log, attn.dt_bias).detach().float().cpu())
        handles.append(attn.a_proj.register_forward_hook(hook))
    try:
        predict_batch(model, values, [512,1024,2048,4096,c['history']], config['evaluation']['chunk_length'], deadline)
    finally:
        for handle in handles: handle.remove()
    rows=[]
    for layer, chunks in enumerate(records):
        logs=torch.cat(chunks,dim=1).numpy()
        assert logs.shape == (c['series'],c['history'],4) and np.isfinite(logs).all() and (logs<=0).all()
        row=alpha_half_lives(logs,c['write_positions'],c['threshold_steps']);row['layer']=layer
        row['mean_alpha']=np.exp(logs.astype(np.float64)).mean(axis=(0,1)).tolist()
        rows.append(row)
    return rows, values[:2,:2049].contiguous()


@torch.no_grad()
def run(plan, output, persist=lambda: None):
    from forecast_reference import ReferenceForecaster
    from forecast_eval_stream import predict_batch
    from forecast_matched_baseline_eval import prepare_cohort
    from forecast_component_adapt import digest_parameters
    from forecast_fixed512_train import save, emit
    import tarfile
    start=time.monotonic();deadline=start+plan['resources']['soft_stop_seconds']
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    state=dict(status='starting',plan=plan,gpu=torch.cuda.get_device_name(),completed=[],progress={},selection={},checks={})
    def update():
        state['elapsed_seconds']=time.monotonic()-start;save(out/'manifest.json',state);persist()
    update()
    try:
        if plan.get('compiler_cache'):
            cache=plan['compiler_cache'];path=Path(cache['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==cache['sha256']
            with tarfile.open(path) as archive:archive.extractall('/tmp',filter='data')
        for name,sha in plan['source_sha256'].items():
            source=Path(__file__).parent/name
            assert hashlib.sha256(source.read_bytes()).hexdigest()==sha
            (out/name).write_bytes(source.read_bytes())
        p=plan['comparison_protocol']
        prepared=prepare_cohort(dict(adapt_eval=dict(test_seed=p['series_seed'],test_series=p['series_count'],histories=p['histories']),data=p['data'],comparison_protocol=p))
        assert prepared['stream_hash']==plan['complete_stream_sha256']
        values=prepared['values'];reference=prepared['data'];hs=p['histories']
        np.savez_compressed(out/'reference.npz',**{k:reference[k] for k in ['theta','query','oracle','bayes']},histories=hs)
        state['verified_reference_hashes']=prepared['verified'];state['complete_stream_sha256']=prepared['stream_hash'];update()
        for cp in plan['checkpoints']:
            path=Path(cp['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==cp['sha256']
            saved=torch.load(path,map_location='cpu',weights_only=False)
            assert saved['completed_steps']==2500 and saved['config']['model']==cp['model']
            assert saved['config']['training']['seed']==cp['seed']
            model=ReferenceForecaster(cp['model']).cuda().float();model.load_state_dict(saved['model']);del saved
            model.eval();model.requires_grad_(False)
            names=set(dict(model.named_parameters()));before=digest_parameters(model,names)
            label=f"s{cp['seed']}";state['active']=label;state['status']='profiling';update()
            rows,check_values=profile(model,plan,deadline)
            selected=[r['selected_heads'] for r in rows]
            state['selection'][label]=rows;save(out/f'{label}_selection.json',rows);update()
            emit('beta_heads_selected',seed=cp['seed'],heads=selected)
            plain=predict_batch(model,check_values,[512,1024,2048],4096,deadline)
            with BetaSchedule(model,[list(range(4)) for _ in range(4)],'none',512) as controller:
                neutral=predict_batch(model,check_values,[512,1024,2048],4096,deadline)
            assert torch.equal(plain,neutral)
            state['checks'][label]=dict(neutral_hook_exact=True,parameter_sha256_before=before)
            predictions=np.full((len(plan['conditions']),len(values),len(hs)),np.nan,dtype=np.float32)
            for vi,condition in enumerate(plan['conditions']):
                state['status']='evaluating';state['progress']=dict(seed=cp['seed'],condition=condition['name'],completed_series=0);update()
                heads=[list(range(4)) for _ in range(4)] if condition['heads']=='all' else selected
                gpu_pred=torch.empty((len(values),len(hs)),device=values.device,dtype=torch.float32)
                with BetaSchedule(model,heads,condition['mode'],condition['turn_on']) as controller:
                    for lo in range(0,len(values),plan['evaluation']['batch_size']):
                        controller.reset();hi=min(lo+plan['evaluation']['batch_size'],len(values))
                        gpu_pred[lo:hi]=predict_batch(model,values[lo:hi],hs,plan['evaluation']['chunk_length'],deadline)
                        if hi%512==0:
                            state['progress']['completed_series']=hi;update()
                pred=gpu_pred.cpu().numpy();assert np.isfinite(pred).all();predictions[vi]=pred
                if vi:np.testing.assert_array_equal(pred[:,0],predictions[0,:,0])
                assert digest_parameters(model,names)==before
                metrics=[dict(history=h,mse=float(np.mean((pred[:,j]-reference['oracle'][:,j])**2))) for j,h in enumerate(hs)]
                row=dict(seed=cp['seed'],condition=condition['name'],metrics=metrics)
                state['completed'].append(row)
                np.savez_compressed(out/f'{label}_predictions.npz',prediction=predictions,histories=hs,conditions=[c['name'] for c in plan['conditions']])
                emit('beta_condition_complete',**row);update()
            state['checks'][label]['parameter_sha256_after']=digest_parameters(model,names)
            del model,gpu_pred,check_values;gc.collect();torch.cuda.empty_cache()
        state['status']='finished';update();return dict(status='finished',completed=len(state['completed']),elapsed_seconds=state['elapsed_seconds'])
    except Exception as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc));update();raise
