"""Per-step state-norm clamp on Alex's frozen 4x256 fixed-512 GDNs, canonical cohort, out to 64k.

From t = T (their training length, 512), after every token, each (series, layer, head)
recurrent state is rescaled to its own norm at t = T.
mode none: same per-step loop, no rescale (the baseline for this loop);
mode cap : scale down only when the norm exceeds its t = T value.
Also records the mean per-(layer, head) state norm at every history (none pass) and, from a
512-step window, per-head gates alpha and beta (for the head-growth analysis).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from forecast_decay_ablation import load_checkpoint, canonical_cohort  # noqa: E402
from forecast_eval_stream import transition_tokens  # noqa: E402

OUT = ROOT / 'results/2026-12-07-ewls-calibration/clamp_alex'


@torch.no_grad()
def run(model, values, hs, T, mode, batch):
    preds, norms = [], []
    for lo in range(0, len(values), batch):
        v = values[lo:lo + batch]
        pred, cache = model(transition_tokens(v, 0, T), states=None, return_state=True)
        out = {T: pred[:, -1]} if T in hs else {}
        L = len(cache)
        ref = [cache[i]['recurrent_state'].flatten(2).norm(dim=-1)[..., None, None] for i in range(L)]
        nrm = {T: torch.stack([r[..., 0, 0].mean(0) for r in ref])}
        for t in range(T, hs[-1]):
            pred, cache = model(transition_tokens(v, t, t + 1), states=cache, return_state=True)
            if mode == 'cap':
                for i in range(L):
                    s = cache[i]['recurrent_state']
                    n = s.flatten(2).norm(dim=-1)[..., None, None].clamp(min=1e-12)
                    s.mul_((ref[i] / n).clamp(max=1.0))
            if t + 1 in hs:
                out[t + 1] = pred[:, -1]
                nrm[t + 1] = torch.stack([cache[i]['recurrent_state'].flatten(2).norm(dim=-1).mean(0) for i in range(L)])
        preds.append(torch.stack([out[h] for h in hs], 1).float().cpu().numpy())
        norms.append(torch.stack([nrm[h] for h in hs]).cpu().numpy() * len(v))
    return np.concatenate(preds), (np.sum(norms, 0) / len(values))


@torch.no_grad()
def gates(model, values, T):
    """Per-layer/head mean alpha, beta over tokens [T/2, T) of 256 series, from the layer inputs."""
    caught = []
    hooks = [blk.attn.register_forward_pre_hook(lambda m, a, k: caught.append(k.get('hidden_states', a[0] if a else None)),
                                                with_kwargs=True) for blk in model.backbone.layers]
    model(transition_tokens(values[:256], 0, T))
    for h in hooks:
        h.remove()
    res = []
    for blk, x in zip(model.backbone.layers, caught):
        m = blk.attn
        x = x.float()
        g = -m.A_log.float().exp() * torch.nn.functional.softplus(m.a_proj(x).float() + m.dt_bias.float())
        beta = m.b_proj(x).float().sigmoid()
        k, _ = m.k_conv1d(x=m.k_proj(x))  # same short conv + silu as the layer, from t = 0
        k = torch.nn.functional.normalize(k.float().unflatten(-1, (-1, m.head_k_dim)), dim=-1)  # in-kernel l2norm
        c2 = torch.zeros_like(beta)
        c2[:, 1:] = (k[:, 1:] * k[:, :-1]).sum(-1).square()  # pre-registered proxy: consecutive-key overlap
        lam = g.exp() * (1 - beta * c2)
        w = slice(T // 2, T)
        lam_w = lam[:, w].mean((0, 1))
        res.append(dict(alpha=g[:, w].exp().mean((0, 1)).tolist(), log_alpha=g[:, w].mean((0, 1)).tolist(),
                        beta=beta[:, w].mean((0, 1)).tolist(), c2=c2[:, w].mean((0, 1)).tolist(),
                        beta_c2=(beta * c2)[:, w].mean((0, 1)).tolist(), lam_eff=lam_w.tolist(),
                        n_eff=(1 / (1 - lam_w).clamp(min=1e-9)).tolist()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--T', type=int, default=512)
    ap.add_argument('--batch', type=int, default=1024)
    a = ap.parse_args()
    plan = json.loads((ROOT / 'results/2026-12-07-decay-ablations-full-scale/resolved_plan.json').read_text())
    ck = next(c for c in plan['checkpoints'] if c['seed'] == a.seed)
    model, cfg, *_ = load_checkpoint(ck['path'], ck['sha256'])
    coh = canonical_cohort()
    hs = [int(h) for h in coh['histories']]
    assert hs[0] == a.T
    values = coh['values']
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(seed=a.seed, checkpoint=ck['path'], T=a.T, histories=hs, cohort=coh['name'],
               gpu=torch.cuda.get_device_name(), bayes=((coh['bayes'] - coh['oracle']) ** 2).mean(0).tolist())
    try:  # a gate-probe bug must not cost the clamp run
        res['gates'] = gates(model, values, a.T)
        # Pre-registered prediction (README, written before this ran): sigma^2 = noise variance = noise_std^2 = 0.25;
        # lam* = the largest per-head lam_eff over all layers/heads; plateau = sigma^2 * (1 - lam*) / 2.
        lam_star = max(l for g_ in res['gates'] for l in g_['lam_eff'])
        res['prediction'] = dict(sigma2=0.25, lam_star=lam_star, n_eff=1 / (1 - lam_star),
                                 plateau=0.25 * (1 - lam_star) / 2)
        print('prediction', res['prediction'], flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        res['gates_error'] = repr(e)
    t0 = time.time()
    for mode in ('none', 'cap'):
        p, n = run(model, values, hs, a.T, mode, a.batch)
        res[mode] = ((p - coh['oracle']) ** 2).mean(0).tolist()
        res[f'{mode}_state_norm'] = n.tolist()  # history x layer x head
        print(f's{a.seed}', mode, ' '.join(f'{h}:{v:.2e}' for h, v in zip(hs, res[mode])), f'{time.time() - t0:.0f}s', flush=True)
        (OUT / f'alex_s{a.seed}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
