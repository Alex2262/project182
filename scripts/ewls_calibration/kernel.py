"""Appendix A.4 validation routes on a fixed checkpoint (pilot 4x128 GDNs, or E1 fixed-lam models).

Route 1 (gates -> kernel, Claim 1): per head, A = E[alpha] I - E[alpha beta k k^T] over tokens [64, 1024)
  of the dev cohort; eigenvalues rho_r, loadings gamma_r = E[q.u_r] E[beta u_r.k]; per-head Kish N_eff of
  the mixture kernel sum_r gamma_r rho_r^n.
Route 2 (Jacobian -> kernel, Approximation 2): for output position j (forecast of y_{j+2} from tokens 0..j),
  w_j(n) = E[ d yhat / d(second entry of token j-n) * y_{j-n} * y_{j+1} ], i.e. the gradient projected on the
  weighted-least-squares/Bayes gradient direction (d yhat_WLS / d y_{i+1} = w(n) y_i y_t / D). Lag 0 is
  excluded (token j also carries y_t itself). Lags are averaged in log-spaced bins before squaring, so
  per-lag noise does not inflate sum w^2.
Route 3 (kernel -> error, Claim 2): predicted excess error sigma^2 / N_eff(j) with sigma^2 = 0.25 (noise
  variance), against the measured MSE vs oracle at history j+1.
Also: A.5 check, the rise (4096 vs 256) binned by |a| against a^2/(1-a^2).
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ewls import (ROOT, OUT, eval_data, FixedDecayForecaster, HISTORIES,  # noqa: E402
                  EVAL_SERIES)
from forecast_models import Forecaster  # noqa: E402
from forecast_data import transition_tokens  # noqa: E402

SIGMA2 = 0.25
JS = [127, 255, 511, 1023, 2047, 4095]  # output positions -> histories 128 ... 4096


def load(name):
    if name.startswith('gdn'):
        seed = int(name[-1])
        pilot = ROOT / 'results/2026-12-02-local-beta-decay-pilot'
        m = Forecaster(json.loads((pilot / 'results.json').read_text())['config']['model'])
        m.load_state_dict(torch.load(pilot / f'base_s{seed}.pt', map_location='cpu'))
        return m, (lambda x: m(x)), None
    r = json.loads((OUT / 'runs' / f'{name}.json').read_text())
    m = FixedDecayForecaster(r['width'], r['heads'], r['width'] // r['heads'], r['lam'])
    m.load_state_dict(torch.load(OUT / 'runs' / f'{name}.pt', map_location='cpu'))
    return m, (lambda x: m(x)[0]), r['lam']


def kish(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


@torch.no_grad()
def route1(model, data, series=128, lo=64, hi=1024):
    x = torch.from_numpy(transition_tokens(data['values'][:series, :hi + 2]).astype(np.float32))
    caught = []
    hooks = [b.mixer.register_forward_pre_hook(lambda m, inp: caught.append(inp[0])) for b in model.blocks]
    model(x)
    for h in hooks:
        h.remove()
    out = []
    for blk, xin in zip(model.blocks, caught):
        m = blk.mixer
        proj = m.qkv(xin).transpose(1, 2)
        conv = F.silu(m.conv(torch.cat((xin.new_zeros(xin.shape[0], m.channels, 3), proj), -1))).transpose(1, 2)
        q, k, _ = conv.split((m.qk_width, m.qk_width, m.width), dim=-1)
        q = F.normalize(q.reshape(*xin.shape[:2], m.heads, m.key_dim), dim=-1, eps=1e-6)[:, lo:hi]
        k = F.normalize(k.reshape(*xin.shape[:2], m.heads, m.key_dim), dim=-1, eps=1e-6)[:, lo:hi]
        alpha = (-m.A_log.exp() * F.softplus(m.a_proj(xin) + m.dt_bias)).exp()[:, lo:hi]
        beta = m.b_proj(xin).sigmoid()[:, lo:hi]
        heads = []
        for h in range(m.heads):
            kh, qh, a_, b_ = k[..., h, :].reshape(-1, m.key_dim), q[..., h, :].reshape(-1, m.key_dim), \
                alpha[..., h].reshape(-1), beta[..., h].reshape(-1)
            ab = (a_ * b_)[:, None]
            Mab = (kh * ab).T @ kh / len(kh)
            A = a_.mean() * torch.eye(m.key_dim) - Mab
            rho, U = torch.linalg.eigh(A.double())
            mu = torch.linalg.eigvalsh(Mab.double())
            gam = (qh.mean(0).double() @ U) * ((b_[:, None] * kh).mean(0).double() @ U)
            rho, gam = rho.numpy(), gam.numpy()
            num = (gam / (1 - rho)).sum()
            den = (gam[:, None] * gam[None, :] / (1 - rho[:, None] * rho[None, :])).sum()
            contrib = np.abs(gam / (1 - rho))
            heads.append(dict(alpha_mean=float(a_.mean()), one_minus_alpha=float(1 - a_.mean()),
                              rho=rho.tolist(), gamma=gam.tolist(), mu=mu.numpy().tolist(),
                              rho_max=float(rho.max()), mean_rate_memory=float(1 / (1 - rho.mean())),
                              rho_dominant=float(rho[contrib.argmax()]),
                              kish_neff_inf=float(num ** 2 / den) if den > 0 else None))
        out.append(heads)
    return out


def log_bins(n_max):
    edges = sorted(set([1, 2, 3, 4, 5, 6, 8] + [int(round(2 ** (e / 4))) for e in range(12, 4 * int(math.log2(n_max)) + 5)]))
    edges = [e for e in edges if e <= n_max] + [n_max + 1]
    return list(zip(edges[:-1], edges[1:]))


def route2(fwd, data, batch=128):
    vals = data['values']
    res = {}
    for j in JS:
        acc = np.zeros(j + 1)
        for lo in range(0, EVAL_SERIES, batch):
            v = vals[lo:lo + batch]
            x = torch.from_numpy(transition_tokens(v[:, :j + 3]).astype(np.float32))[:, :j + 1].requires_grad_(True)
            fwd(x)[:, j].sum().backward()
            g = x.grad[:, :, 1].numpy()  # d yhat_j / d y_{i+1} (second entry of token i), i = 0..j
            i = np.arange(j + 1)
            acc[j - i] += (g * v[:, i] * v[:, [j + 1]]).sum(0)
        w = acc / EVAL_SERIES
        w[0] = np.nan
        bins = log_bins(j)
        means = np.array([np.nanmean(w[a:b]) for a, b in bins])
        width = np.array([b - a for a, b in bins])
        s1, s2 = (width * means).sum(), (width * means ** 2).sum()
        res[j] = dict(bins=bins, bin_mean=means.tolist(), neff=float(s1 ** 2 / s2), w_raw=w[1:].tolist())
        print(f'  j={j} N_eff={res[j]["neff"]:.1f}', flush=True)
    return res


def a5(name):
    if not name.startswith('gdn'):
        return None
    data = eval_data()
    pr = np.load(ROOT / f'results/2026-12-02-local-beta-decay-pilot/base_s{name[-1]}_pred.npy')
    ph = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    err = (pr - data['theta'][:, None] * data['values'][:, ph]) ** 2
    ab = np.abs(data['theta'])
    out = []
    for lo, hi in [(0, .3), (.3, .6), (.6, .8), (.8, .95)]:
        s = (ab >= lo) & (ab < hi)
        a2 = (data['theta'][s] ** 2 / (1 - data['theta'][s] ** 2)).mean()
        out.append(dict(bin=[lo, hi], n=int(s.sum()), mse256=float(err[s, 4].mean()), mse4096=float(err[s, 8].mean()),
                        rise=float(err[s, 8].mean() - err[s, 4].mean()), a2_over_1ma2=float(a2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='gdn_s0|gdn_s1|gdn_s2 or an E1 run key like mem128_T128_s0')
    a = ap.parse_args()
    torch.set_num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', 8)))
    t0 = time.time()
    model, fwd, lam = load(a.model)
    model.eval()
    data = eval_data()
    res = dict(model=a.model, sigma2=SIGMA2, lam=lam)
    if a.model.startswith('gdn'):
        res['route1'] = route1(model, data)
        print('route1 done', f'{time.time() - t0:.0f}s', flush=True)
        mse = json.loads((OUT / 'gdn_probe.json').read_text())[f'base_s{a.model[-1]}']['mse']
    else:
        mse = json.loads((OUT / 'runs' / f'{a.model}.json').read_text())['mse']
        res['kish_true'] = {j: (1 + lam) / (1 - lam) * (1 - lam ** j) / (1 + lam ** j) for j in JS}
    res['route2'] = route2(fwd, data)
    res['route3'] = {j: dict(history=j + 1, measured=mse[HISTORIES.index(j + 1)],
                             predicted=SIGMA2 / res['route2'][j]['neff'],
                             ratio=mse[HISTORIES.index(j + 1)] / (SIGMA2 / res['route2'][j]['neff'])) for j in JS}
    res['a5'] = a5(a.model)
    res['seconds'] = time.time() - t0
    (OUT / 'kernel').mkdir(exist_ok=True)
    (OUT / 'kernel' / f'{a.model}.json').write_text(json.dumps(res, indent=1))
    for j, r in res['route3'].items():
        print(f'h={j + 1} N_eff={res["route2"][j]["neff"]:.1f} pred={r["predicted"]:.2e} meas={r["measured"]:.2e} ratio={r["ratio"]:.2f}', flush=True)
    print('total', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
