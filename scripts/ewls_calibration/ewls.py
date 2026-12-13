"""EWLS calibration: does a trained network with an imposed memory length match EWLS?

Subcommands
  train   : one-mixing-layer model with fixed decay lam (S <- lam*S + k v^T, no delta
            term, no data-dependent gates), trained on AR(1) histories of length T.
  gdn     : probes of the pilot 4x128 GDNs (results/2026-12-02-local-beta-decay-pilot):
            per-head state norms over t, state-rescaling interventions, and gate-based
            effective memory lam_eff = alpha * (1 - beta * (k_t . k_{t-1})^2).
  analyze : EWLS references on the same cohort, tables and figures.

Model (train): input Linear(2,w) -> pre-MLP residual block (per-token features, so v and k
can be any function of the token (y[t-1], y[t])) -> ONE decayed-linear-attention block
(same q/k/v, RMS-norm, output gate as the GDN; no short conv, so every stored sum has
weights exactly lam^(t-i)) -> MLP -> output. With one mixing layer the best any readout can
do is a function of lam-discounted sums, i.e. EWLS with that lam.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from forecast_data import sample_streams, transition_tokens, references, posterior_moments  # noqa: E402
from forecast_models import Forecaster  # noqa: E402

OUT = ROOT / 'results/2026-12-07-ewls-calibration'
EVAL_SEED, EVAL_SERIES, EVAL_LEN = 777_001, 512, 4096
HISTORIES = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
BOUND, NOISE = 0.95, 0.5


# ---------------------------------------------------------------- fixed-decay model
class FixedDecayMixer(nn.Module):
    def __init__(self, width, heads, key_dim, lam, chunk=64):
        super().__init__()
        self.heads, self.key_dim, self.value_dim = heads, key_dim, width // heads
        self.chunk, self.lam = chunk, float(lam)
        self.qkv = nn.Linear(width, 2 * heads * key_dim + width, bias=False)
        self.output_gate = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.rms_weight = nn.Parameter(torch.ones(self.value_dim))

    def forward(self, x, state=None):
        B, T, W = x.shape
        H, K, V = self.heads, self.key_dim, self.value_dim
        q, k, v = F.silu(self.qkv(x)).split((H * K, H * K, W), dim=-1)
        q = F.normalize(q.reshape(B, T, H, K), dim=-1, eps=1e-6).transpose(1, 2)
        k = F.normalize(k.reshape(B, T, H, K), dim=-1, eps=1e-6).transpose(1, 2)
        v = v.reshape(B, T, H, V).transpose(1, 2)
        S = x.new_zeros(B, H, K, V) if state is None else state
        loglam = math.log(self.lam)
        outs = []
        for s in range(0, T, self.chunk):
            qc, kc, vc = q[:, :, s:s + self.chunk], k[:, :, s:s + self.chunk], v[:, :, s:s + self.chunk]
            L = qc.shape[2]
            idx = torch.arange(L, device=x.device, dtype=x.dtype)
            diff = idx[:, None] - idx[None, :]
            D = torch.where(diff >= 0, (diff.clamp(min=0) * loglam).exp(), torch.zeros_like(diff))
            out = ((idx + 1) * loglam).exp()[:, None] * (qc @ S) + ((qc @ kc.transpose(-1, -2)) * D) @ vc
            w_end = ((L - 1 - idx) * loglam).exp()
            S = math.exp(L * loglam) * S + (kc * w_end[:, None]).transpose(-1, -2) @ vc
            outs.append(out / math.sqrt(K))
        r = torch.cat(outs, 2).transpose(1, 2)  # B,T,H,V
        r = r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-5) * self.rms_weight
        r = r.reshape(B, T, W) * F.silu(self.output_gate(x))
        return self.output(r), S


class MLP(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm, self.net = nn.LayerNorm(w), nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(self, x):
        return x + self.net(self.norm(x))


class FixedDecayForecaster(nn.Module):
    def __init__(self, width, heads, key_dim, lam):
        super().__init__()
        self.input = nn.Linear(2, width)
        self.pre = MLP(width)
        self.norm1 = nn.LayerNorm(width)
        self.mixer = FixedDecayMixer(width, heads, key_dim, lam)
        self.post = MLP(width)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)

    def forward(self, tokens, state=None):
        x = self.pre(self.input(tokens))
        m, state = self.mixer(self.norm1(x), state)
        x = self.post(x + m)
        return self.output(self.norm(x)).squeeze(-1), state


def lr_at(step, steps, peak, warm):
    if step < warm:
        return peak * (0.1 + 0.9 * step / warm)
    prog = (step - warm) / max(1, steps - warm)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * prog))


def eval_data():
    return sample_streams(EVAL_SEED, EVAL_SERIES, EVAL_LEN)


@torch.no_grad()
def predict_fixed(model, data, device, rescale=None, chunk=512, batch=128):
    """Predictions at HISTORIES. rescale=(t, c): multiply the state by c after t tokens."""
    model.eval()
    idx = np.asarray(HISTORIES) - 1
    preds, norms = np.zeros((EVAL_SERIES, len(HISTORIES))), []
    for lo in range(0, EVAL_SERIES, batch):
        x = torch.from_numpy(transition_tokens(data['values'][lo:lo + batch, :EVAL_LEN + 2]).astype(np.float32)).to(device)
        bounds = sorted(set([0, EVAL_LEN] + list(range(chunk, EVAL_LEN, chunk)) + HISTORIES[:-1]
                            + ([rescale[0]] if rescale else [])))
        S, outs, nrm = None, [], []
        for a, b in zip(bounds[:-1], bounds[1:]):
            y, S = model(x[:, a:b], S)
            outs.append(y)
            if rescale and b == rescale[0]:
                S = S * rescale[1]
            if b in HISTORIES:
                nrm.append(S.flatten(2).norm(dim=-1).mean(0).cpu().numpy())  # per head
        preds[lo:lo + batch] = torch.cat(outs, 1).cpu().numpy()[:, idx]
        norms.append(np.stack(nrm))
    return preds, np.mean(norms, 0)


def cmd_train(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    lam = 1 - 1 / a.mem
    key = f'mem{a.mem}_T{a.train_len}_s{a.seed}'
    out = OUT / 'runs'; out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    model = FixedDecayForecaster(a.width, a.heads, a.width // a.heads, lam).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    t0, losses = time.time(), []
    for step in range(a.steps):
        d = sample_streams(10_000_000 * (a.seed + 1) + step, a.batch, a.train_len)
        x = torch.from_numpy(transition_tokens(d['values']).astype(np.float32)).to(dev)
        y = torch.from_numpy(d['values'][:, 2:].astype(np.float32)).to(dev)
        for g in opt.param_groups:
            g['lr'] = lr_at(step, a.steps, a.lr, a.steps // 20)
        loss = ((model(x)[0] - y) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(loss.item())
        if step % 250 == 0 or step == a.steps - 1:
            print(f'{key} step {step} loss {np.mean(losses[-50:]):.4f} {time.time() - t0:.0f}s', flush=True)
    train_s = time.time() - t0
    data = eval_data()
    oracle = data['theta'][:, None] * data['values'][:, HISTORIES]
    res = dict(key=key, mem=a.mem, lam=lam, train_len=a.train_len, seed=a.seed, steps=a.steps,
               batch=a.batch, width=a.width, heads=a.heads, train_seconds=train_s,
               final_train_loss=float(np.mean(losses[-100:])), histories=HISTORIES)
    preds, norms = predict_fixed(model, data, dev)
    np.save(out / f'{key}_pred.npy', preds)
    res['mse'] = ((preds - oracle) ** 2).mean(0).tolist()
    res['state_norm'] = norms.tolist()
    # Scale interventions: readout is RMS-normalised per head, so a pure rescale can only
    # act through the relative weight of later writes.
    res['rescale'] = {}
    for t, c in [(a.train_len, 10.0), (a.train_len, 0.1), (1024, 0.1)]:
        p, _ = predict_fixed(model, data, dev, rescale=(t, c))
        res['rescale'][f't{t}_x{c:g}'] = ((p - oracle) ** 2).mean(0).tolist()
    res['total_seconds'] = time.time() - t0
    torch.save(model.state_dict(), out / f'{key}.pt')
    (out / f'{key}.json').write_text(json.dumps(res, indent=1))
    print(key, 'MSE', ' '.join(f'{h}:{m:.2e}' for h, m in zip(HISTORIES, res['mse'])),
          f'train {train_s:.0f}s total {res["total_seconds"]:.0f}s', flush=True)


# ---------------------------------------------------------------- GDN probes
@torch.no_grad()
def cmd_gdn(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    pilot = ROOT / 'results/2026-12-02-local-beta-decay-pilot'
    cfg = json.loads((pilot / 'results.json').read_text())['config']['model']
    data = eval_data()
    oracle = data['theta'][:, None] * data['values'][:, HISTORIES]
    out = {}
    for seed in (0, 1, 2):
        model = Forecaster(cfg).to(dev)
        model.load_state_dict(torch.load(pilot / f'base_s{seed}.pt', map_location=dev))
        model.eval()
        r = {}

        def run(rescale=None, batch=128):
            preds, norms = np.zeros((EVAL_SERIES, len(HISTORIES))), []
            bounds = sorted(set([0, EVAL_LEN] + list(range(512, EVAL_LEN, 512)) + HISTORIES[:-1]
                                + ([rescale[0]] if rescale else [])))
            for lo in range(0, EVAL_SERIES, batch):
                x = torch.from_numpy(transition_tokens(data['values'][lo:lo + batch, :EVAL_LEN + 2]).astype(np.float32)).to(dev)
                st, outs, nrm = None, [], []
                for s0, s1 in zip(bounds[:-1], bounds[1:]):
                    y, st = model(x[:, s0:s1], st, return_state=True)
                    outs.append(y)
                    if rescale and s1 == rescale[0]:
                        st = [dict(s, memory=s['memory'] * rescale[1]) for s in st]
                    if s1 in HISTORIES:
                        nrm.append(torch.stack([s['memory'].flatten(2).norm(dim=-1).mean(0) for s in st]).cpu().numpy())
                preds[lo:lo + batch] = torch.cat(outs, 1).cpu().numpy()[:, np.asarray(HISTORIES) - 1]
                norms.append(np.stack(nrm))
            return preds, np.mean(norms, 0)  # norms: hist x layer x head

        p, norms = run()
        r['mse'] = ((p - oracle) ** 2).mean(0).tolist()
        r['state_norm'] = norms.tolist()
        r['rescale'] = {}
        for t, c in [(128, 10.0), (128, 0.1), (1024, 0.1), (1024, 10.0)]:
            pp, _ = run((t, c))
            r['rescale'][f't{t}_x{c:g}'] = ((pp - oracle) ** 2).mean(0).tolist()

        # gate-based effective memory, per layer/head, from one full-length forward
        x = torch.from_numpy(transition_tokens(data['values'][:128, :EVAL_LEN + 2]).astype(np.float32)).to(dev)
        caught = []
        hooks = [b.mixer.register_forward_pre_hook(lambda m, inp: caught.append(inp[0])) for b in model.blocks]
        model(x)
        for h in hooks:
            h.remove()
        gates = []
        for blk, xin in zip(model.blocks, caught):
            m = blk.mixer
            proj = m.qkv(xin).transpose(1, 2)
            conv = F.silu(m.conv(torch.cat((xin.new_zeros(xin.shape[0], m.channels, 3), proj), -1))).transpose(1, 2)
            _, k, _ = conv.split((m.qk_width, m.qk_width, m.width), dim=-1)
            k = F.normalize(k.reshape(*xin.shape[:2], m.heads, m.key_dim), dim=-1, eps=1e-6)
            alpha = (-m.A_log.exp() * F.softplus(m.a_proj(xin) + m.dt_bias)).exp()  # B,T,H
            beta = m.b_proj(xin).sigmoid()
            c2 = torch.zeros_like(beta)
            c2[:, 1:] = (k[:, 1:] * k[:, :-1]).sum(-1).square()
            lam = alpha * (1 - beta * c2)
            win = {}
            for name, (u, w) in {'64-128': (64, 128), '1024-4096': (1024, 4096)}.items():
                win[name] = dict(alpha=alpha[:, u:w].mean((0, 1)).tolist(), beta=beta[:, u:w].mean((0, 1)).tolist(),
                                 c2=c2[:, u:w].mean((0, 1)).tolist(), lam_eff=lam[:, u:w].mean((0, 1)).tolist(),
                                 n_eff=(1 / (1 - lam[:, u:w].mean((0, 1))).clamp(min=1e-9)).tolist())
            gates.append(win)
        r['gates'] = gates
        out[f'base_s{seed}'] = r
        print(f'base_s{seed}', 'MSE', ' '.join(f'{h}:{m:.2e}' for h, m in zip(HISTORIES, r['mse'])), flush=True)
    (OUT / 'gdn_probe.json').write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- analysis
def ewls_curves(values, theta, lams):
    """Excess MSE vs oracle at HISTORIES for EWLS (clipped OLS) and EWLS-Bayes
    (bounded-uniform posterior mean computed from the lam-discounted sums)."""
    out = {}
    oracle = theta[:, None] * values[:, HISTORIES]
    for lam in lams:
        sxx = np.zeros(len(theta)); sxy = np.zeros(len(theta))
        ols, bay = [], []
        for t in range(1, EVAL_LEN + 1):
            sxx = lam * sxx + values[:, t - 1] ** 2
            sxy = lam * sxy + values[:, t - 1] * values[:, t]
            if t in HISTORIES:
                a_ols = np.clip(np.divide(sxy, sxx, out=np.zeros_like(sxy), where=sxx > 0), -BOUND, BOUND)
                a_bay = posterior_moments(sxx.copy(), sxy.copy(), BOUND, NOISE)[0]
                ols.append(a_ols * values[:, t]); bay.append(a_bay * values[:, t])
        out[lam] = dict(ols=((np.stack(ols, 1) - oracle) ** 2).mean(0),
                        bayes=((np.stack(bay, 1) - oracle) ** 2).mean(0))
    return out


def cmd_analyze(a):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = eval_data()
    oracle = data['theta'][:, None] * data['values'][:, HISTORIES]
    ref = references(data['values'], HISTORIES)
    bayes = ((ref['bayes_mean'] - oracle) ** 2).mean(0)
    runs = [json.loads(p.read_text()) for p in sorted((OUT / 'runs').glob('*.json'))]
    mems = sorted({r['mem'] for r in runs})
    ew = ewls_curves(data['values'], data['theta'], [1 - 1 / m for m in mems] + [1.0])
    summary = dict(histories=HISTORIES, bayes=bayes.tolist(),
                   ewls={str(m): {k: v.tolist() for k, v in ew[1 - 1 / m].items()} for m in mems},
                   ols_full={k: v.tolist() for k, v in ew[1.0].items()},
                   closed_form={str(m): NOISE ** 2 * (1 / m) / (2 - 1 / m) for m in mems})
    # pilot GDN |theta|-binned plateau (E0)
    pilot = ROOT / 'results/2026-12-02-local-beta-decay-pilot'
    bins = [0, 0.3, 0.6, 0.8, 0.95]
    ab = np.abs(data['theta'])
    binned = {}
    for s in (0, 1, 2):
        pr = np.load(pilot / f'base_s{s}_pred.npy')  # pilot histories 16..4096
        ph = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
        orc = data['theta'][:, None] * data['values'][:, ph]
        err = (pr - orc) ** 2
        binned[f's{s}'] = {f'{lo}-{hi}': err[(ab >= lo) & (ab < hi)].mean(0).tolist() for lo, hi in zip(bins[:-1], bins[1:])}
    summary['pilot_theta_binned'] = dict(histories=ph, bins=binned)
    # per-run ratio tables
    table = {}
    for r in runs:
        e = np.asarray(summary['ewls'][str(r['mem'])]['bayes'])
        table[r['key']] = dict(mse=r['mse'], ratio_to_ewls_bayes=(np.asarray(r['mse']) / e).tolist(),
                               ratio_to_bayes=(np.asarray(r['mse']) / bayes).tolist(),
                               rescale=r['rescale'], state_norm=r['state_norm'],
                               train_seconds=r['train_seconds'], total_seconds=r['total_seconds'])
    summary['runs'] = table
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))

    # figures: E1 (T=128) model vs EWLS per memory
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(mems)))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for m, c in zip(mems, cols):
        rs = [r for r in runs if r['mem'] == m and r['train_len'] == 128]
        if rs:
            mse = np.mean([r['mse'] for r in rs], 0)
            ax[0].plot(HISTORIES, mse, 'o-', color=c, label=f'model, 1/(1-λ)={m}')
            ax[1].plot(HISTORIES, mse / np.asarray(summary['ewls'][str(m)]['bayes']), 'o-', color=c, label=f'{m}')
        ax[0].plot(HISTORIES, summary['ewls'][str(m)]['bayes'], '--', color=c, alpha=0.8)
    ax[0].plot(HISTORIES, bayes, 'k:', label='Bayes')
    for x in ax:
        x.set_xscale('log', base=2); x.axvline(128, color='grey', lw=0.8)
    ax[0].set_yscale('log'); ax[0].set_ylabel('MSE vs oracle'); ax[0].set_xlabel('history')
    ax[0].set_title('Fixed-λ model (solid) vs EWLS-Bayes same λ (dashed); T=128')
    ax[0].legend(fontsize=7)
    ax[1].axhline(1, color='k', lw=0.8); ax[1].set_yscale('log')
    ax[1].set_title('model / EWLS-Bayes (mean of seeds)'); ax[1].set_xlabel('history'); ax[1].legend(fontsize=7, title='memory')
    fig.tight_layout(); fig.savefig(OUT / 'e1_calibration.png', dpi=130)

    # E2: memory x train length
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    e2_mems = sorted({r['mem'] for r in runs if r['train_len'] != 128})
    for x, m in zip(ax, e2_mems):
        for T, c in zip((64, 128, 256), ('C0', 'C1', 'C2')):
            rs = [r for r in runs if r['mem'] == m and r['train_len'] == T and r['seed'] == 0]
            if rs:
                x.plot(HISTORIES, rs[0]['mse'], 'o-', color=c, label=f'T={T}')
                x.axvline(T, color=c, lw=0.8, ls=':')
        x.plot(HISTORIES, summary['ewls'][str(m)]['bayes'], 'k--', label='EWLS-Bayes')
        x.set_xscale('log', base=2); x.set_yscale('log'); x.set_title(f'1/(1-λ)={m}'); x.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'e2_memory_vs_T.png', dpi=130)
    # per-step clamp: GDN vs fixed-lam control
    cl = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / 'clamp').glob('*.json'))}
    if cl:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for x, prefix, title in ((ax[0], 'gdn_base', 'Pilot 4x128 GDN (T=128)'),
                                 (ax[1], 'mem2048_T128', 'Fixed-λ control, memory 2048 (T=128)')):
            for i, (k, r) in enumerate(sorted((k, r) for k, r in cl.items() if k.startswith(prefix))):
                x.plot(HISTORIES, r['none'], 'o-', color=f'C{i}', label=f'{k[-2:]} no clamp')
                x.plot(HISTORIES, r['cap'], 's--', color=f'C{i}', label=f'{k[-2:]} norm held at t=128')
            x.plot(HISTORIES, bayes, 'k:', label='Bayes')
            x.axvline(128, color='grey', lw=0.8)
            x.set_xscale('log', base=2); x.set_yscale('log'); x.set_xlabel('history'); x.set_title(title)
            x.legend(fontsize=7)
        ax[0].set_ylabel('MSE vs oracle')
        fig.tight_layout(); fig.savefig(OUT / 'clamp.png', dpi=130)
    print(json.dumps({k: [f'{v:.2f}' for v in t['ratio_to_ewls_bayes']] for k, t in table.items()}, indent=0))


# ---------------------------------------------------------------- per-step norm clamp
@torch.no_grad()
def cmd_clamp(a):
    """After t >= T, hold each (series, layer, head) state norm at its value at T, every step.
    mode none: no change (checks the per-step loop); cap: scale down only if above; fix: set exactly."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = eval_data()
    oracle = data['theta'][:, None] * data['values'][:, HISTORIES]
    x = torch.from_numpy(transition_tokens(data['values'][:, :EVAL_LEN + 2]).astype(np.float32)).to(dev)
    if a.model == 'gdn':
        pilot = ROOT / 'results/2026-12-02-local-beta-decay-pilot'
        model = Forecaster(json.loads((pilot / 'results.json').read_text())['config']['model']).to(dev)
        model.load_state_dict(torch.load(pilot / f'base_s{a.seed}.pt', map_location=dev))
        step = lambda xs, st: model(xs, st, return_state=True)
        get = lambda st: [s['memory'] for s in st]
        put = lambda st, mems: [dict(s, memory=m) for s, m in zip(st, mems)]
        key = f'gdn_base_s{a.seed}'
    else:
        r = json.loads((OUT / 'runs' / f'{a.model}_s{a.seed}.json').read_text())
        model = FixedDecayForecaster(r['width'], r['heads'], r['width'] // r['heads'], r['lam']).to(dev)
        model.load_state_dict(torch.load(OUT / 'runs' / f'{a.model}_s{a.seed}.pt', map_location=dev))
        step = lambda xs, st: model(xs, st)
        get = lambda st: [st]
        put = lambda st, mems: mems[0]
        key = f'{a.model}_s{a.seed}'
    model.eval()
    T = a.T
    res = dict(key=key, T=T, histories=HISTORIES)
    t0 = time.time()
    for mode in ('none', 'cap', 'fix'):
        y, st = step(x[:, :T], None)
        outs = [y]
        ref = [m.flatten(2).norm(dim=-1)[..., None, None] for m in get(st)]
        for t in range(T, EVAL_LEN):
            y, st = step(x[:, t:t + 1], st)
            outs.append(y)
            mems = []
            for m, r0 in zip(get(st), ref):
                n = m.flatten(2).norm(dim=-1)[..., None, None].clamp(min=1e-12)
                f = (r0 / n).clamp(max=1.0) if mode == 'cap' else r0 / n
                mems.append(m * f if mode != 'none' else m)
            st = put(st, mems)
        p = torch.cat(outs, 1).cpu().numpy()[:, np.asarray(HISTORIES) - 1]
        res[mode] = ((p - oracle) ** 2).mean(0).tolist()
        print(key, mode, ' '.join(f'{h}:{v:.2e}' for h, v in zip(HISTORIES, res[mode])), f'{time.time() - t0:.0f}s', flush=True)
    (OUT / 'clamp').mkdir(exist_ok=True)
    (OUT / 'clamp' / f'{key}.json').write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- head growth vs alpha (no runs)
def cmd_heads(a):
    """Which heads' states grow past T? Compare per-head 1/(1-alpha) and delta-rule memory with growth."""
    from scipy.stats import spearmanr
    g = json.loads((OUT / 'gdn_probe.json').read_text())
    rows = []
    for k, r in g.items():
        N = np.asarray(r['state_norm'])  # hist x layer x head
        for L, w in enumerate(r['gates']):
            for h in range(len(w['64-128']['alpha'])):
                al = w['64-128']['alpha'][h]
                rows.append(dict(model=k, layer=L, head=h, alpha=al, alpha_memory=1 / (1 - al),
                                 beta=w['64-128']['beta'][h], delta_memory=w['64-128']['n_eff'][h],
                                 growth_1024=N[7, L, h] / N[4, L, h], growth_4096=N[-1, L, h] / N[4, L, h]))
    grow = np.log([r['growth_4096'] for r in rows])
    res = dict(rows=rows,
               spearman_growth_vs_alpha_memory=spearmanr(np.log([r['alpha_memory'] for r in rows]), grow)[0],
               spearman_growth_vs_delta_memory=spearmanr(np.log([r['delta_memory'] for r in rows]), grow)[0],
               spearman_growth_vs_beta=spearmanr([r['beta'] for r in rows], grow)[0])
    am, gr = np.array([r['alpha_memory'] for r in rows]), np.exp(grow)
    res['threshold_T128'] = dict(n_long=int((am > 128).sum()), frac_long_grow=float((gr[am > 128] > 1.2).mean()),
                                 n_short=int((am <= 128).sum()), frac_short_grow=float((gr[am <= 128] > 1.2).mean()))
    (OUT / 'head_growth.json').write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != 'rows'})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--mem', type=int, required=True)
    t.add_argument('--train-len', type=int, default=128)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--steps', type=int, default=1500)
    t.add_argument('--batch', type=int, default=64)
    t.add_argument('--width', type=int, default=64)
    t.add_argument('--heads', type=int, default=4)
    t.add_argument('--lr', type=float, default=1e-3)
    c = sub.add_parser('clamp')
    c.add_argument('--model', required=True, help="'gdn' or a fixed-decay run prefix like mem2048_T128")
    c.add_argument('--seed', type=int, required=True)
    c.add_argument('--T', type=int, default=128)
    sub.add_parser('gdn'); sub.add_parser('analyze'); sub.add_parser('heads')
    a = ap.parse_args()
    {'train': cmd_train, 'gdn': cmd_gdn, 'analyze': cmd_analyze, 'clamp': cmd_clamp, 'heads': cmd_heads}[a.cmd](a)


if __name__ == '__main__':
    main()
