"""Quick CPU experiments on Alex's AR(1) task with a small Gated DeltaNet.

Task (as in Alex2262/project182): a ~ U[-0.95, 0.95] per series, y_0 = 0,
y_{t+1} = a y_t + N(0, 0.5^2). Token j = (y_{j-1}, y_j); output at token j forecasts y_{j+1}.
Metric: squared error against the oracle mean a*y_j. Bayes: y_j * E[a | transitions so far].

Model: 4 layers x width 128 x 4 heads GDN, built from the pilot's Block (FLA parameters,
exact reference recurrence). A sequential recurrence with logging and a beta-schedule hook is
used for evaluation and is checked against the parallel reference.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from types import SimpleNamespace
from scipy.stats import truncnorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blocks import Block, gdn_reference

SIGMA = 0.5


# ---------------------------------------------------------------- data + Bayes
def sample(n, T, seed):
    g = np.random.default_rng(seed)
    a = g.uniform(-0.95, 0.95, n)
    y = np.zeros((n, T + 1))
    e = SIGMA * g.standard_normal((n, T))
    for t in range(T):
        y[:, t + 1] = a * y[:, t] + e[:, t]
    return a, y                                   # y: (n, T+1), y[:,0] = 0


def tokens(y):                                    # (n, T, 2): token j = (y_{j-1}, y_j), j = 1..T
    return np.stack([y[:, :-1], y[:, 1:]], -1)


def bayes_forecast(a_unused, y, positions):
    """Exact posterior-mean forecast y_j * E[a | transitions 0..j-1], uniform prior on [-.95,.95]."""
    out = {}
    sxx = np.cumsum(y[:, :-1] ** 2, 1)            # sxx[:, j-1] = sum_{s<j} y_s^2
    sxy = np.cumsum(y[:, :-1] * y[:, 1:], 1)
    for j in positions:
        Sxx, Sxy = sxx[:, j - 1], sxy[:, j - 1]
        mu = np.where(Sxx > 0, Sxy / np.maximum(Sxx, 1e-12), 0.0)
        sd = np.where(Sxx > 0, SIGMA / np.sqrt(np.maximum(Sxx, 1e-12)), 1e6)
        lo, hi = (-0.95 - mu) / sd, (0.95 - mu) / sd
        Ea = truncnorm.mean(lo, hi, loc=mu, scale=sd)
        out[j] = y[:, j] * Ea
    return out


# ---------------------------------------------------------------- model
class ToyGDN(nn.Module):
    def __init__(self, width=128, layers=4, heads=4, state=32):
        super().__init__()
        conf = SimpleNamespace(family='gated_deltanet', n_embd=width, n_head=heads, state_size=state)
        self.read_in = nn.Linear(2, width)
        self.blocks = nn.ModuleList([Block(conf, i) for i in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.read_out = nn.Linear(width, 1)

    def forward(self, tok):                       # parallel exact reference (training)
        z = self.read_in(tok)
        for b in self.blocks:
            z = b(z)
        return self.read_out(self.norm(z))[..., 0]

    @torch.no_grad()
    def forward_recurrent(self, tok, beta_scale=None, log=False):
        """Sequential recurrence. beta_scale(layer, T) -> (T, H) multiplier or None."""
        logs = []
        z = self.read_in(tok)
        for li, b in enumerate(self.blocks):
            x = b.norm1(z)
            y, lg = gdn_recurrent(b.mixer, x, None if beta_scale is None else beta_scale(li, x.shape[1]), log)
            logs.append(lg)
            z = z + y
            z = z + b.mlp(b.norm2(z))
        return self.read_out(self.norm(z))[..., 0], logs


def gdn_recurrent(layer, x, scale, log):
    B, T, _ = x.shape
    def pc(proj, conv):
        v = proj(x).transpose(1, 2)
        v = F.conv1d(v, conv.weight, conv.bias, padding=layer.conv_size - 1, groups=v.shape[1])
        return F.silu(v[:, :, :T].transpose(1, 2))
    H, dk, dv = layer.num_heads, layer.head_k_dim, layer.head_v_dim
    q = pc(layer.q_proj, layer.q_conv1d).reshape(B, T, H, dk)
    k = pc(layer.k_proj, layer.k_conv1d).reshape(B, T, H, dk)
    v = pc(layer.v_proj, layer.v_conv1d).reshape(B, T, H, dv)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    alpha = torch.exp(-layer.A_log.exp() * F.softplus(layer.a_proj(x) + layer.dt_bias))   # (B,T,H)
    beta = layer.b_proj(x).sigmoid()
    if scale is not None:
        if isinstance(scale, tuple):          # (beta multiplier (T,H), mask (T,H) where decay is switched off)
            scale, no_decay = scale
            alpha = torch.where(no_decay[None], torch.ones_like(alpha), alpha)
        beta = beta * scale[None]
    S = x.new_zeros(B, H, dk, dv)
    out = x.new_empty(B, T, H, dv)
    for t in range(T):
        S = alpha[:, t, :, None, None] * S
        kt = k[:, t]
        pred = torch.einsum('bhk,bhkv->bhv', kt, S)
        S = S + beta[:, t, :, None, None] * kt[..., None] * (v[:, t] - pred)[:, :, None, :]
        out[:, t] = torch.einsum('bhk,bhkv->bhv', q[:, t], S) / dk ** 0.5   # same scaling as the parallel reference
    gate = layer.g_proj(x).reshape(B, T, H, dv)
    o = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + layer.o_norm.eps)
    o = o * layer.o_norm.weight * F.silu(gate)
    lg = {'k': k, 'alpha': alpha, 'beta': beta} if log else None
    return layer.o_proj(o.reshape(B, T, -1)), lg


# ---------------------------------------------------------------- train / eval
def set_slow_heads(m, head=3, dt=1e-5, A=1.0):
    """Give one head per layer a near-1 decay at initialization: half-life ~ ln2/(A*dt) steps."""
    with torch.no_grad():
        for b in m.blocks:
            b.mixer.A_log[head] = math.log(A)
            b.mixer.dt_bias[head] = dt + math.log(-math.expm1(-dt))


def train(L, steps, seed, out, lr=1e-3, batch=64, slow_init=False):
    torch.manual_seed(seed)
    m = ToyGDN()
    if slow_init:
        set_slow_heads(m)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    t0, hist = time.time(), []
    for s in range(steps):
        a, y = sample(batch, L + 1, 10_000_000 * seed + s)
        tok = torch.tensor(tokens(y[:, :L + 1]), dtype=torch.float32)   # L tokens
        tgt = torch.tensor(y[:, 2:L + 2], dtype=torch.float32)          # y_{j+1}
        loss = ((m(tok) - tgt) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if (s + 1) % 250 == 0:
            hist.append({'step': s + 1, 'loss': loss.item(), 'sec': time.time() - t0})
            print(json.dumps(hist[-1]), flush=True)
    torch.save(m.state_dict(), out)
    return hist


def evaluate(m, n, T, positions, beta_scale=None, seed=777):
    a, y = sample(n, T + 1, seed)
    tok = torch.tensor(tokens(y[:, :T + 1]), dtype=torch.float32)
    preds = []
    for i in range(0, n, 32):
        p, _ = m.forward_recurrent(tok[i:i + 32], beta_scale)
        preds.append(p.double().numpy())
    pred = np.concatenate(preds)
    bay = bayes_forecast(a, y, positions)
    res = {}
    for j in positions:
        oracle = a * y[:, j]
        res[j] = {'model': float(np.mean((pred[:, j - 1] - oracle) ** 2)),
                  'bayes': float(np.mean((bay[j] - oracle) ** 2))}
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, default=128)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--slow-init', action='store_true')
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    train(a.L, a.steps, a.seed, a.out, lr=a.lr, slow_init=a.slow_init)
