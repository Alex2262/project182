"""Diagnostics and add-ons for the full-scale decay ablations (run after the main batch).

Subcommands (CUDA):
  audit    : ||S_t||_F and readout ||S_t q_t|| per layer and head, per condition,
             on the head-selection cohort (repeats Dhruv's table at full size)
  shift    : regime-shift check (Dhruv's H2b): the AR slope switches mid-series;
             MSE before and at several lags after the switch
  eval     : like forecast_decay_ablation eval, but a condition may stack a
             test-time schedule on a trained arm's own schedule (optional 4th cell)

All conditions use the shared out-of-kernel gate path (see forecast_decay_schedule).
"""
import argparse
import json
import math
import os
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_decay_schedule as fds  # noqa: E402
from forecast_decay_schedule import DecaySchedule, precomputed_gate  # noqa: E402
from forecast_decay_ablation import (load_checkpoint, get_cohort, mse_rows, deterministic, versions,  # noqa: E402
                                     digest_params)
from forecast_data import sample_streams  # noqa: E402
from forecast_eval_stream import predict_batch, transition_tokens as stream_tokens  # noqa: E402
from forecast_fixed512_train import save, emit  # noqa: E402


# ------------------------------------------------------------ conditions
class _Composed:
    """Registry proxy: apply the trained arm's alpha transform, then the test-time one."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def alpha_transform(self, layer, log_alpha):
        if self.first is not None:
            log_alpha = self.first[0].alpha_transform(self.first[1], log_alpha)
        if self.second is not None:
            log_alpha = self.second[0].alpha_transform(self.second[1], log_alpha)
        return log_alpha


class Stacked:
    """Enter a trained schedule and a test-time schedule together.

    Beta hooks compose on b_proj (g_trained * g_test * beta); alpha transforms are
    composed through one registry entry per layer. Each schedule keeps its own
    position counters, which advance identically.
    """

    def __init__(self, trained, test):
        self.trained, self.test = trained, test

    def __enter__(self):
        self.test.__enter__()
        test_entries = {k: fds._ALPHA_REGISTRY.pop(k) for k in list(fds._ALPHA_REGISTRY)
                        if fds._ALPHA_REGISTRY[k][0] is self.test}
        self.trained.__enter__()
        self.keys = set(test_entries)
        for k in list(fds._ALPHA_REGISTRY):
            if fds._ALPHA_REGISTRY[k][0] is self.trained:
                self.keys.add(k)
        for k in self.keys:
            tr = fds._ALPHA_REGISTRY.get(k)
            te = test_entries.get(k)
            layer = (tr or te)[1]
            fds._ALPHA_REGISTRY[k] = (_Composed(tr, te), layer)
        return self

    def __exit__(self, *args):
        for k in self.keys:
            fds._ALPHA_REGISTRY.pop(k, None)
        # Inner schedules pop their own (now absent) keys harmlessly and remove hooks.
        self.trained.__exit__(*args)
        self.test.__exit__(*args)


def make_condition(model, cond, trained):
    """cond: dict(label, beta, alpha, heads, t0, p, [stack_on_trained]). Returns a context manager."""
    if cond.get('label') == 'trained_schedule':
        return trained if trained is not None else nullcontext()
    test = None
    if not (cond['beta'] == 'const' and cond['alpha'] == 'const'):
        test = DecaySchedule(model, cond['heads'], cond['beta'], cond['alpha'], cond['t0'], cond['p'])
    if cond.get('stack_on_trained'):
        assert trained is not None
        return Stacked(trained, test) if test is not None else trained
    assert trained is None or test is None, 'set stack_on_trained to combine schedules'
    return test if test is not None else (trained if trained is not None else nullcontext())


# ------------------------------------------------------------ audit
@torch.no_grad()
def cmd_audit(job):
    out = Path(job['output']); out.mkdir(parents=True, exist_ok=False)
    rows = []
    for model_spec in job['models']:
        model, cfg, decay, digest, trained = load_checkpoint(model_spec['checkpoint'], model_spec.get('sha256'))
        c = job['cohort']
        d = sample_streams(c['seed'], c['series'], max(job['positions']) + 1)
        values = torch.from_numpy(d['values'].astype(np.float32)).cuda()
        layers = model.backbone.layers
        for cond in model_spec['conditions']:
            qs = {}
            hooks = [blk.attn.q_conv1d.register_forward_hook(
                lambda m, i, o, li=li: qs.__setitem__(li, (o[0] if isinstance(o, tuple) else o)[:, -1].float()))
                for li, blk in enumerate(layers)]
            try:
                with precomputed_gate(), make_condition(model, cond, trained):
                    cache, last = None, 0
                    for pos in job['positions']:
                        while last < pos:
                            stop = min(pos, last + job['chunk_length'])
                            _, cache = model(stream_tokens(values, last, stop), states=cache, return_state=True)
                            last = stop
                        for li, blk in enumerate(layers):
                            a = blk.attn
                            S = cache[li]['recurrent_state'].float()  # B, H, (V, K) or (K, V)
                            q = F.normalize(qs[li].reshape(len(values), a.num_heads, a.head_k_dim), dim=-1, eps=1e-6)
                            if S.shape[-1] == a.head_k_dim:
                                read = torch.einsum('bhvk,bhk->bhv', S, q)
                            else:
                                read = torch.einsum('bhkv,bhk->bhv', S, q)
                            rows.append(dict(model=model_spec['label'], seed=model_spec['seed'],
                                             condition=cond['label'], position=pos, layer=li,
                                             state_fro=S.flatten(2).norm(dim=-1).mean(0).tolist(),
                                             readout=read.norm(dim=-1).mean(0).tolist()))
            finally:
                for h in hooks:
                    h.remove()
            emit('audit_condition', model=model_spec['label'], seed=model_spec['seed'], condition=cond['label'])
        del model
        torch.cuda.empty_cache()
        save(out / 'audit.json', dict(job=job, rows=rows))
    save(out / 'audit.json', dict(job=job, rows=rows, status='finished'))


# ------------------------------------------------------------ regime shift
def shift_cohort(seed, series, length, switch, bound=.95, noise_std=.5):
    """y[t+1] = a(t) y[t] + e; a = a1 for transitions t < switch, a2 afterwards (independent draws)."""
    ss = np.random.SeedSequence(seed).spawn(3)
    a1 = np.random.default_rng(ss[0]).random(series) * (2 * bound) - bound
    a2 = np.random.default_rng(ss[1]).random(series) * (2 * bound) - bound
    noise = np.random.default_rng(ss[2]).normal(scale=noise_std, size=(length + 1, series))
    values = np.zeros((series, length + 2))
    for t in range(length + 1):
        a = a1 if t < switch else a2
        values[:, t + 1] = a * values[:, t] + noise[t]
    return values, a1, a2


@torch.no_grad()
def cmd_shift(job):
    out = Path(job['output']); out.mkdir(parents=True, exist_ok=False)
    c = job['cohort']
    hs = c['histories']
    values, a1, a2 = shift_cohort(c['seed'], c['series'], max(hs), c['switch'])
    oracle = np.where(np.asarray(hs)[None, :] < c['switch'], a1[:, None], a2[:, None]) * values[:, hs]
    vt = torch.from_numpy(values.astype(np.float32)).cuda()
    rows = []
    for model_spec in job['models']:
        model, cfg, decay, digest, trained = load_checkpoint(model_spec['checkpoint'], model_spec.get('sha256'))
        for cond in model_spec['conditions']:
            pred = torch.empty((len(vt), len(hs)), device='cuda')
            with precomputed_gate(), make_condition(model, cond, trained):
                for lo in range(0, len(vt), job['batch_size']):
                    hi = min(lo + job['batch_size'], len(vt))
                    pred[lo:hi] = predict_batch(model, vt[lo:hi], hs, job['chunk_length'])
            p = pred.cpu().numpy(); assert np.isfinite(p).all()
            for j, h in enumerate(hs):
                err = (p[:, j] - oracle[:, j]) ** 2
                rows.append(dict(model=model_spec['label'], seed=model_spec['seed'], condition=cond['label'],
                                 history=int(h), lag_after_switch=int(h - c['switch']), mse=float(err.mean()),
                                 series_se=float(err.std(ddof=1) / math.sqrt(len(err)))))
            emit('shift_condition', model=model_spec['label'], seed=model_spec['seed'], condition=cond['label'],
                 mse=[r['mse'] for r in rows[-len(hs):]])
        del model
        torch.cuda.empty_cache()
        save(out / 'shift.json', dict(job=job, rows=rows))
    save(out / 'shift.json', dict(job=job, rows=rows, status='finished'))


# ------------------------------------------------------------ eval with stacking
@torch.no_grad()
def cmd_eval(job):
    out = Path(job['output']); out.mkdir(parents=True, exist_ok=False)
    cohort = get_cohort(job['cohort'])
    state = dict(job=job, gpu=torch.cuda.get_device_name(), versions=versions(),
                 cohort=dict(name=cohort['name'], seed=cohort['seed'], histories=cohort['histories'],
                             stream_sha256=cohort['stream_sha256'], verified=cohort['verified']),
                 rows=[], slurm_job=os.environ.get('SLURM_JOB_ID'))
    np.savez_compressed(out / 'reference.npz', theta=cohort['theta'], query=cohort['query'],
                        oracle=cohort['oracle'], bayes=cohort['bayes'], histories=cohort['histories'])
    preds = {}
    t = time.monotonic()
    for model_spec in job['models']:
        model, cfg, decay, digest, trained = load_checkpoint(model_spec['checkpoint'], model_spec.get('sha256'))
        before = digest_params(model)
        for cond in model_spec['conditions']:
            key = f"{model_spec['label']}_s{model_spec['seed']}__{cond['label']}"
            pred = torch.empty((len(cohort['values']), len(cohort['histories'])), device='cuda')
            with precomputed_gate(), make_condition(model, cond, trained):
                for lo in range(0, len(cohort['values']), job['batch_size']):
                    hi = min(lo + job['batch_size'], len(cohort['values']))
                    pred[lo:hi] = predict_batch(model, cohort['values'][lo:hi], cohort['histories'], job['chunk_length'])
            p = pred.cpu().numpy(); assert np.isfinite(p).all()
            preds[key] = p
            state['rows'] += mse_rows(p, cohort, model=model_spec['label'], seed=model_spec['seed'],
                                      condition=cond['label'], t0=cond.get('t0'), p=cond.get('p'),
                                      checkpoint_sha256=digest)
            assert digest_params(model) == before
            emit('condition_done', key=key, mse_last=state['rows'][-1]['mse'], seconds=time.monotonic() - t)
            np.savez_compressed(out / 'predictions.npz', **preds)
            save(out / 'result.json', state)
        del model
        torch.cuda.empty_cache()
    state['status'] = 'finished'
    save(out / 'result.json', state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['audit', 'shift', 'eval'])
    ap.add_argument('--job', required=True)
    a = ap.parse_args()
    deterministic(); torch.set_num_threads(4)
    job = json.loads(Path(a.job).read_text())
    dict(audit=cmd_audit, shift=cmd_shift, eval=cmd_eval)[a.cmd](job)


if __name__ == '__main__':
    main()
