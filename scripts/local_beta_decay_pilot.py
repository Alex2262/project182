"""Local (Apple MPS/CPU) pilot: does a built-in beta step-size decay let a GDN
trained on short histories keep improving at long test histories?

Hypothesis (LMS view): the delta rule is online regression with step size beta.
A constant step size leaves a misadjustment floor; the Bayes forecaster behaves
like a step size that decays as 1/t. Training on short histories never rewards
learning a decaying step, and the gates have no access to position. If we give
the gates a position-dependent multiplier min(1, T0/t)^p, a model trained only
on 128-step histories should keep improving well past 128.

Arms (same data, init seed and schedule within a seed):
  base    : unmodified pure-PyTorch GDN from src/forecast_models.py
  learned : beta *= min(1, T0/t)^p, p and T0 learned per head (p starts ~0.02)
  split   : heads 0..H/2-1 of every layer use fixed p=1, T0=16; others unchanged
  slow    : heads 0..H/2-1 initialized with alpha ~ 0.999; no beta decay
  combined: slow alpha init AND fixed p=1, T0=16 on the same heads
  learned2: like learned, but p is a direct parameter (>= 0) starting at 0.1
  learned05: like learned2, p starts at 0.5
  learned1 : like learned2, p starts at 1.0
  rls     : heads 0..H/2-1 have alpha fixed at exactly 1 (no fading) AND fixed
            p=1, T0=16 (1/t writes, RLS-like); other heads unchanged

Falsified if learned/split do not beat base at long histories, or if learned
p stays near 0 in every head.

This is a small exploratory pilot on a dev cohort (not the canonical
ar1_comparison_v1 cohort, which is for the 4x256 checkpoints).
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from forecast_models import Forecaster, DeltaMixer, delta_chunk  # noqa: E402
from forecast_data import sample_streams, transition_tokens, references  # noqa: E402


class DecayDeltaMixer(DeltaMixer):
    def __init__(self, width, heads, key_dim, chunk_size, mode):
        super().__init__(width, heads, key_dim, chunk_size)
        self.mode = mode
        if mode == 'learned':
            # v1 (as run on 2026-12-02): softplus(-4) ~ 0.018 start; its gradient is
            # scaled by sigmoid(-4) ~ 0.018, so p effectively trained ~50x slower.
            self.p_raw = torch.nn.Parameter(torch.full((heads,), -4.0))
            self.log_t0 = torch.nn.Parameter(torch.full((heads,), math.log(16.0)))
        elif mode in ('learned2', 'learned05', 'learned1'):
            # v2: p is the parameter itself (clamped >= 0), starts at 0.1 (learned2)
            # or 0.5 (learned05), trains at normal rate.
            p0 = {'learned2': 0.1, 'learned05': 0.5, 'learned1': 1.0}[mode]
            self.p_direct = torch.nn.Parameter(torch.full((heads,), p0))
            self.log_t0 = torch.nn.Parameter(torch.full((heads,), math.log(16.0)))
        elif mode in ('split', 'combined', 'rls'):
            mask = torch.zeros(heads); mask[:heads // 2] = 1.0
            self.register_buffer('p_fixed', mask)
            self.register_buffer('log_t0_fixed', torch.full((heads,), math.log(16.0)))
        elif mode != 'slow':
            raise ValueError(mode)

    def slow_alpha_init(self, alpha=0.999):
        """Heads 0..H/2-1 start with alpha ~ `alpha` (A=1, softplus(dt_bias) = -log alpha)."""
        h = self.heads // 2
        with torch.no_grad():
            self.A_log[:h] = 0.0
            self.dt_bias[:h] = math.log(math.expm1(-math.log(alpha)))

    def exponents(self):
        if self.mode == 'learned':
            return F.softplus(self.p_raw), self.log_t0.exp()
        if self.mode in ('learned2', 'learned05', 'learned1'):
            return self.p_direct.clamp(min=0.0), self.log_t0.exp()
        if self.mode in ('split', 'combined', 'rls'):
            return self.p_fixed, self.log_t0_fixed.exp()
        return None, None

    def empty_state(self, x):
        state = super().empty_state(x)
        state['pos'] = 0
        return state

    def forward(self, x, state=None):
        if state is None:
            state = self.empty_state(x)
        start = state['pos']
        projected = self.qkv(x).transpose(1, 2)
        conv_input = torch.cat((state['conv'], projected), dim=-1)
        convolved = F.silu(self.conv(conv_input)).transpose(1, 2)
        q, k, v = convolved.split((self.qk_width, self.qk_width, self.width), dim=-1)
        q = F.normalize(q.reshape(*x.shape[:2], self.heads, self.key_dim), dim=-1, eps=1e-6)
        k = F.normalize(k.reshape_as(q), dim=-1, eps=1e-6)
        v = v.reshape(*x.shape[:2], self.heads, self.value_dim)
        log_alpha = -self.A_log.exp() * F.softplus(self.a_proj(x) + self.dt_bias)
        if self.mode == 'rls':
            # no fading on the 1/t heads: alpha == 1 exactly
            log_alpha = log_alpha * (1.0 - self.p_fixed)
        beta = self.b_proj(x).sigmoid()
        p, t0 = self.exponents()
        if p is not None:
            # t = number of transitions observed so far (1-indexed, global in series)
            t = torch.arange(start + 1, start + x.shape[1] + 1, device=x.device, dtype=x.dtype)
            log_ratio = (torch.log(t0)[None, :] - torch.log(t)[:, None]).clamp(max=0.0)  # T,H
            beta = beta * torch.exp(p[None, :] * log_ratio)[None]
        memory, outputs = state['memory'], []
        for s in range(0, x.shape[1], self.chunk_size):
            sl = slice(s, s + self.chunk_size)
            out, memory = delta_chunk(q[:, sl], k[:, sl], v[:, sl], log_alpha[:, sl], beta[:, sl], memory)
            outputs.append(out)
        result = torch.cat(outputs, dim=1)
        result = result * torch.rsqrt(result.square().mean(-1, keepdim=True) + 1e-5)
        result = result * self.rms_weight
        result = result.reshape_as(x) * F.silu(self.output_gate(x))
        new_state = {'memory': memory, 'conv': conv_input[:, :, -3:].contiguous(),
                     'pos': start + x.shape[1]}
        return self.output(result), new_state


def build(cfg, mode, seed):
    torch.manual_seed(seed)
    model = Forecaster(cfg)
    if mode != 'base':
        for block in model.blocks:
            old = block.mixer
            new = DecayDeltaMixer(cfg['width'], cfg['heads'], cfg['key_dim'], cfg['chunk_size'], mode)
            # identical initial weights across arms within a seed
            missing = new.load_state_dict(old.state_dict(), strict=False)
            assert not missing.unexpected_keys
            if mode in ('slow', 'combined'):
                new.slow_alpha_init()
            block.mixer = new
    return model


@torch.no_grad()
def evaluate(model, device, data, histories, chunk=512, batch=128):
    model.eval()
    T = max(histories)
    preds = np.zeros((len(data['values']), len(histories)))
    idx = np.asarray(histories) - 1
    for lo in range(0, len(data['values']), batch):
        values = data['values'][lo:lo + batch, :T + 2]
        x = torch.from_numpy(transition_tokens(values).astype(np.float32)).to(device)
        states, outs = None, []
        for s in range(0, T, chunk):
            y, states = model(x[:, s:s + chunk], states, return_state=True)
            outs.append(y)
        out = torch.cat(outs, 1).cpu().numpy()
        preds[lo:lo + batch] = out[:, idx]
    model.train()
    oracle = data['theta'][:, None] * data['values'][:, histories]
    return preds, oracle


def lr_at(step, steps, peak, warm):
    if step < warm:
        return peak * (0.1 + 0.9 * step / warm)
    prog = (step - warm) / max(1, steps - warm)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default='base,learned,split')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--train-len', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--eval-series', type=int, default=512)
    ap.add_argument('--eval-len', type=int, default=4096)
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    ap.add_argument('--width', type=int, default=128)
    ap.add_argument('--eval-batch', type=int, default=128)
    ap.add_argument('--protocol', type=Path)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(family='gated_deltanet', width=a.width, heads=4, key_dim=a.width // 4, chunk_size=64, layers=4)
    histories = [h for h in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096] if h <= a.eval_len]
    eval_seed = 777_001
    if a.protocol:
        protocol = json.loads(a.protocol.read_text())
        histories = protocol['histories']
        eval_seed = protocol['series_seed']
        a.eval_series, a.eval_len = protocol['series_count'], max(histories)
        assert np.__version__ == protocol['sampler_numpy_version']
        sampler = Path(__file__).resolve().parents[1] / 'src/forecast_data.py'
        assert hashlib.sha256(sampler.read_bytes()).hexdigest() == protocol['sampler_source_sha256']
        # Match canonical x86 coefficient arithmetic on Apple Silicon.
        bound, noise_std = protocol['data']['bound'], protocol['data']['noise_std']
        parameter_seed, innovation_seed = np.random.SeedSequence(eval_seed).spawn(2)
        theta = np.random.default_rng(parameter_seed).random(a.eval_series) * (2 * bound) - bound
        noise = np.random.default_rng(innovation_seed).normal(
            scale=noise_std, size=(a.eval_len + 1, a.eval_series))
        values = np.zeros((a.eval_series, a.eval_len + 2))
        for t in range(a.eval_len + 1):
            values[:, t + 1] = theta * values[:, t] + noise[t]
        del noise
        data = dict(values=values, theta=theta)
        root = Path(__file__).resolve().parents[1]
        with np.load(root / protocol['reference_source']) as saved:
            for name, expected in protocol['reference_array_sha256'].items():
                assert hashlib.sha256(np.ascontiguousarray(saved[name]).tobytes()).hexdigest() == expected, name
            np.testing.assert_array_equal(histories, saved['histories'])
            np.testing.assert_array_equal(theta, saved['theta'])
            np.testing.assert_array_equal(values[:, histories], saved['query'])
            np.testing.assert_array_equal(theta[:, None] * values[:, histories], saved['oracle'])
            for lo in range(0, a.eval_series, a.eval_batch):
                hi = lo + a.eval_batch
                local = references(values[lo:hi], histories, bound, noise_std)
                np.testing.assert_allclose(local['bayes_mean'], saved['bayes'][lo:hi], atol=1e-12, rtol=0)
            ref = dict(bayes_mean=saved['bayes'])
        print('Verified cohort', protocol['protocol_id'], flush=True)
        a.protocol = protocol['protocol_id']
    else:
        data = sample_streams(eval_seed, a.eval_series, a.eval_len)
        ref = references(data['values'], histories)
    bayes_mse = ((ref['bayes_mean'] - data['theta'][:, None] * data['values'][:, histories]) ** 2).mean(0)
    results = json.loads((out / 'results.json').read_text()) if (out / 'results.json').exists() else {}
    results['config'] = dict(model=cfg, args=vars(a), histories=histories, eval_seed=eval_seed,
                             bayes_mse=bayes_mse.tolist())
    for seed in [int(s) for s in a.seeds.split(',')]:
        for arm in a.arms.split(','):
            key = f'{arm}_s{seed}'
            if key in results.get('runs', {}):
                print('skip', key); continue
            model = build(cfg, arm, seed).to(a.device)
            opt = torch.optim.Adam(model.parameters(), lr=a.lr)
            t0 = time.time(); losses = []; p_traj = []
            for step in range(a.steps):
                # same training series for every arm within a seed
                d = sample_streams(10_000_000 * (seed + 1) + step, a.batch, a.train_len)
                x = torch.from_numpy(transition_tokens(d['values']).astype(np.float32)).to(a.device)
                y = torch.from_numpy(d['values'][:, 2:].astype(np.float32)).to(a.device)
                for g in opt.param_groups:
                    g['lr'] = lr_at(step, a.steps, a.lr, a.steps // 20)
                loss = ((model(x) - y) ** 2).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                losses.append(loss.item())
                if step % 100 == 0 or step == a.steps - 1:
                    ps = [blk.mixer.exponents() for blk in model.blocks if isinstance(blk.mixer, DecayDeltaMixer)]
                    if ps and ps[0][0] is not None:
                        p_traj.append(dict(step=step, p=[x[0].tolist() for x in ps], T0=[x[1].tolist() for x in ps]))
                if step % 250 == 0 or step == a.steps - 1:
                    extra = ''
                    if p_traj:
                        allp = np.concatenate([np.ravel(x) for x in p_traj[-1]['p']])
                        extra = f' p mean {allp.mean():.3f} [{allp.min():.3f},{allp.max():.3f}]'
                    print(f'{key} step {step} loss {np.mean(losses[-50:]):.4f} {time.time()-t0:.0f}s{extra}', flush=True)
            preds, oracle = evaluate(model, a.device, data, histories, batch=a.eval_batch)
            mse = ((preds - oracle) ** 2).mean(0)
            se = ((preds - oracle) ** 2).std(0, ddof=1) / math.sqrt(len(preds))
            gates = {}
            for li, block in enumerate(model.blocks):
                m = block.mixer
                if isinstance(m, DecayDeltaMixer) and m.exponents()[0] is not None:
                    p, t0_ = m.exponents()
                    gates[f'L{li}'] = dict(p=p.tolist(), T0=t0_.tolist())
                gates.setdefault(f'L{li}', {})['alpha_mean_sigmoid_free'] = (
                    -m.A_log.exp() * F.softplus(m.dt_bias)).exp().tolist()
            results.setdefault('runs', {})[key] = dict(
                arm=arm, seed=seed, mse=mse.tolist(), series_se=se.tolist(),
                final_train_loss=float(np.mean(losses[-100:])), seconds=time.time() - t0, gates=gates,
                p_trajectory=p_traj, train_len=a.train_len, batch=a.batch)
            torch.save(model.state_dict(), out / f'{key}.pt')
            np.save(out / f'{key}_pred.npy', preds)
            (out / 'results.json').write_text(json.dumps(results, indent=1))
            print(key, 'MSE', ' '.join(f'{h}:{m:.2e}' for h, m in zip(histories, mse)), flush=True)


if __name__ == '__main__':
    main()
