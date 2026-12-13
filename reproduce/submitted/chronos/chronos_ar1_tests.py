"""Chronos-Bolt on the paper's AR(1) task: (1) error vs context, (2) packet tests scaled to fit Chronos's window.
Run:  pip install chronos-forecasting scipy
      python chronos_ar1_tests.py --model amazon/chronos-bolt-mini      (CPU is fine; a few minutes)
      python chronos_ar1_tests.py --mock-bayes                          (self-test: Bayes as the 'model' -> gains = 1)
Task: a ~ U[-0.95, 0.95], y_{t+1} = a y_t + N(0, 0.5^2), y_0 = 0. Chronos gets raw values y_0..y_t and forecasts y_{t+1}
(median). Error is vs the oracle mean a*y_t, exactly as in the paper. Bayes = y_t * E[a | history] (truncated normal)."""
import argparse, json
import numpy as np
from scipy.stats import truncnorm
SIG, BOUND = 0.5, 0.95

def bayes_next(y):                      # y: (n, t+1) values y_0..y_t -> Bayes forecast of y_{t+1}
    U = (y[:, :-1] ** 2).sum(1); V = (y[:, :-1] * y[:, 1:]).sum(1)
    mu = np.where(U > 0, V / np.maximum(U, 1e-12), 0.0); sd = np.where(U > 0, SIG / np.sqrt(np.maximum(U, 1e-12)), 1e6)
    Ea = truncnorm.mean((-BOUND - mu) / sd, (BOUND - mu) / sd, loc=mu, scale=sd)
    return y[:, -1] * Ea

def ar(g, a, y0, steps):
    y = np.zeros((len(a), steps + 1)); y[:, 0] = y0
    for t in range(steps): y[:, t + 1] = a * y[:, t] + SIG * g.standard_normal(len(a))
    return y

class Model:
    def __init__(self, name, mock):
        self.mock = mock
        if not mock:
            import torch
            from chronos import BaseChronosPipeline
            self.torch = torch
            self.p = BaseChronosPipeline.from_pretrained(name, device_map='cpu', torch_dtype=torch.float32)
    def next(self, y, batch=256):        # one-step median forecast of y_{t+1} from y_0..y_t
        if self.mock: return bayes_next(y)
        out = []
        for i in range(0, len(y), batch):
            ctx = self.torch.tensor(y[i:i + batch], dtype=self.torch.float32)
            q, _ = self.p.predict_quantiles(ctx, prediction_length=1, quantile_levels=[0.5])
            out.append(q[:, 0, 0].numpy())
        return np.concatenate(out).astype(np.float64)

def gain(d, b): return float((d * b).sum() / (b * b).sum())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='amazon/chronos-bolt-mini')
    ap.add_argument('--mock-bayes', action='store_true'); ap.add_argument('--n', type=int, default=512)
    ap.add_argument('--max-context', type=int, default=2048, help='Chronos-Bolt context cap (check model card)')
    a_ = ap.parse_args(); M = Model(a_.model, a_.mock_bayes); g = np.random.default_rng(0); n = a_.n; R = {}

    # 0. precision floor: near noise-free AR(1) (noise 0.05). Error here is mostly Chronos's own resolution limit.
    a = g.uniform(-0.95, 0.95, n); y = np.zeros((n, 257))
    for t in range(256): y[:, t + 1] = a * y[:, t] + 0.05 * g.standard_normal(n)
    R['precision_check_err_over_signal'] = float(np.mean((M.next(y) - a * y[:, -1]) ** 2) / np.mean(y[:, -1] ** 2))

    # 1. error vs context
    a = g.uniform(-0.95, 0.95, n); y = ar(g, a, 0.0, a_.max_context + 1); R['error_vs_context'] = {}
    for t in [16, 32, 64, 128, 256, 512, 1024, 2048]:
        if t > a_.max_context: break
        h = y[:, :t + 1]; orc = a * h[:, -1]
        R['error_vs_context'][t] = {'chronos': float(np.mean((M.next(h) - orc) ** 2)), 'bayes': float(np.mean((bayes_next(h) - orc) ** 2))}

    # 2. packet tests, scaled to a 512-step window (paper used 512 vs 8k prefixes with 512-step packets)
    P, SHORT, LONG = 64, 64, 448
    a = g.uniform(-0.9, 0.9, n); resp = {}
    for name, pre in (('short', SHORT), ('long', LONG)):
        h = ar(g, a, 0.0, pre); pA = ar(g, a, h[:, -1], P); pB = ar(g, a, h[:, -1], P); pB[:, -1] = pA[:, -1]
        sA = np.concatenate([h, pA[:, 1:]], 1); sB = np.concatenate([h, pB[:, 1:]], 1)
        d = M.next(sB) - M.next(sA); b = bayes_next(sB) - bayes_next(sA)
        resp[name] = gain(d, b) * np.sqrt(np.mean(b ** 2)); resp[name + '_b'] = np.sqrt(np.mean(b ** 2)); R['gain_' + name] = gain(d, b)
    R['C1_long_over_short'] = float(resp['long'] / resp['short']); R['C1_bayes_long_over_short'] = float(resp['long_b'] / resp['short_b'])

    # persistence: prefix 256 + packet 64 + identical continuation; gain at delays 0, 64, 192
    h = ar(g, a, 0.0, 256); pA = ar(g, a, h[:, -1], P); pB = ar(g, a, h[:, -1], P); pB[:, -1] = pA[:, -1]
    cont = ar(g, a, pA[:, -1], 192); R['persistence_gain'] = {}
    for dl in (0, 64, 192):
        sA = np.concatenate([h, pA[:, 1:], cont[:, 1:dl + 1]], 1); sB = np.concatenate([h, pB[:, 1:], cont[:, 1:dl + 1]], 1)
        R['persistence_gain'][dl] = gain(M.next(sB) - M.next(sA), bayes_next(sB) - bayes_next(sA))

    # strong vs weak: 384-step histories, weak = early part scaled by 0.3 (same LS estimate, less evidence),
    # identical last 64 steps, then the packet. reduction = 100 (1 - rho), rho as in the paper's appendix C.
    E, Rr = 384, 64; h = ar(g, a, 0.0, E + Rr); pA = ar(g, a, h[:, -1], P); pB = ar(g, a, h[:, -1], P); pB[:, -1] = pA[:, -1]
    D, B = {}, {}
    for name, sc in (('strong', 1.0), ('weak', 0.3)):
        hh = h.copy(); hh[:, :E + 1] *= sc
        sA = np.concatenate([hh, pA[:, 1:]], 1); sB = np.concatenate([hh, pB[:, 1:]], 1)
        D[name] = M.next(sB) - M.next(sA); B[name] = bayes_next(sB) - bayes_next(sA)
    R['C3_reduction'] = float(100 * (1 - (D['strong'] * B['weak']).sum() / (D['weak'] * B['weak']).sum()))
    R['C3_bayes_reduction'] = float(100 * (1 - (B['strong'] * B['weak']).sum() / (B['weak'] * B['weak']).sum()))
    print(json.dumps(R, indent=1)); json.dump(R, open('chronos_results.json' if not a_.mock_bayes else 'mock_results.json', 'w'), indent=1)

if __name__ == '__main__': main()
