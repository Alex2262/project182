"""Noise-vs-lag test (LMS tradeoff). Each series has coefficient a1 for transitions t < tau and a2 after.
From one run we measure two independent things:
  F    = forecast error floor just before the switch (mean over t in [tau-128, tau)),
  lag  = mean memory lag = area under the normalized step response r(D) = (ahat(tau+D) - a2)/(a1 - a2),
         ahat(t) = sum_i pred_i(t) y_i(t) / sum_i y_i(t)^2 across series.
For any linear averaging estimator (exponential or boxcar window) N_eff = 2*lag and F = sigma^2/N_eff,
so the law is  F * lag = sigma^2 / 2 = 0.125.  efficiency = 0.125 / (F*lag) <= ~1: the share of the floor explained
by finite memory; the rest is non-memory error (bias / readout)."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from toy_ar1 import ToyGDN, tokens, SIGMA
from lms_train import SchedGDN
torch.set_num_threads(1)
import os
AMP = float(os.environ.get("AMP", "0.3"))
TAU, T, A1, A2, N = 1024, 4096, -AMP, AMP, 256
def switch_series(n, seed, a1=A1, a2=A2):
    g = np.random.default_rng(seed); y = np.zeros((n, T + 1)); e = SIGMA * g.standard_normal((n, T))
    for t in range(T):
        y[:, t + 1] = (a1 if t < TAU else a2) * y[:, t] + e[:, t]
    return y
def analyze(pred, y):                       # pred[:, j-1] forecasts y_{j+1} = a(j) y_j
    j = np.arange(1, T + 1); yj = y[:, 1:T + 1]
    aj = np.where(j < TAU, A1, A2)
    ahat = (pred * yj).sum(0) / (yj ** 2).sum(0)
    pre = (j >= TAU - 128) & (j < TAU)
    F = float(np.mean((pred[:, pre] - aj[pre] * yj[:, pre]) ** 2))
    # steady-state shrinkage s (ahat_ss = s*a), measured before the switch; a1 = -a2 so the same s applies after it.
    # Normalizing by the shrunk levels removes estimator bias from the lag (bias stays in F).
    sh = float(np.mean(ahat[pre]) / A1)
    r = (ahat[j >= TAU] - sh * A2) / (sh * A1 - sh * A2)
    lag = float(r.sum())
    tail = float(np.mean(r[-256:]))         # >0.05 means the step response has not finished: lag is a lower bound
    return {'F': F, 'lag': lag, 'F_x_lag': F * lag, 'efficiency': 0.125 / (F * lag), 'r_tail': tail, 'shrink': sh,
            'r_at': {d: float(r[d]) for d in [0, 64, 256, 1024, 2048] if d < len(r)}}
def slow_mult(c):
    slow = [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 3)]
    def f(li, TT):
        s = torch.ones(TT, 4)
        for (l, h) in slow:
            if l == li: s[:, h] = c
        return s
    return f
def run_model(kind, ckpt, c):
    y = switch_series(N, 4242); tok = torch.tensor(tokens(y), dtype=torch.float32)
    if kind == 'toy':
        m = ToyGDN(); m.load_state_dict(torch.load(ckpt)); m.eval()
        fn = None if c == 1 else slow_mult(c)
        pred = np.concatenate([m.forward_recurrent(tok[i:i + 32], fn)[0].double().numpy() for i in range(0, N, 32)])
    else:
        m = SchedGDN(kind); m.load_state_dict(torch.load(ckpt), strict=False); m.eval()
        pred = np.concatenate([m.forward_rec(tok[i:i + 32]).double().numpy() for i in range(0, N, 32)])
    return analyze(pred, y)
def calibrate():                            # ideal estimators: exponential windows and the growing (Bayes-like) average
    y = switch_series(2000, 99); yp, yn = y[:, :-1], y[:, 1:]
    out = {}
    for W in [32, 128, 512]:
        lam = 1 - 1 / W; sxy = np.zeros(2000); sxx = np.zeros(2000); preds = np.zeros((2000, T))
        for t in range(T):                  # estimate from transitions < t+1 ... forecast y_{t+2}? keep model indexing:
            preds[:, t] = (sxy / np.maximum(sxx, 1e-9)) * y[:, t + 1]
            sxy = lam * sxy + yp[:, t + 1 - 1 + 1 - 1] * yn[:, t] if False else lam * sxy + y[:, t] * y[:, t + 1]
            sxx = lam * sxx + y[:, t] ** 2
        out[f'EW_W{W}'] = analyze(preds, y)
    return out
if __name__ == '__main__':
    name = sys.argv[1]
    R = calibrate() if name == 'calib' else run_model(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    print(name, json.dumps(R), flush=True)
    Path(f'toyruns/lms/switch_{name}_amp{AMP}.json').write_text(json.dumps(R, indent=1))
