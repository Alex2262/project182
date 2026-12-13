"""Test-time coupled fix: position clock vs evidence counter, on frozen toy GDNs (all heads).
  pos : gamma_t = min(1, T0 / t)
  evid: gamma_t = min(1, tau_h / c_t),  c_t = running sum of the head's own beta up to t,
        tau_h = T0 * (head's mean beta on ordinary calibration series)  -> both shrink equally on typical data
Coupled: beta *= gamma, log(alpha) *= gamma.
mode 'exp8' : evidence-strength test.  mode 'long': forecast error out to 16k (windowed averages)."""
import json, sys, torch, numpy as np, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src')
from toy_ar1 import ToyGDN, sample, tokens, bayes_forecast, SIGMA
torch.set_num_threads(1)
T0 = 128

def mixer(layer, x, var, tau, rec):
    B, T, _ = x.shape
    def pc(proj, conv):
        v = proj(x).transpose(1, 2)
        v = F.conv1d(v, conv.weight, conv.bias, padding=layer.conv_size - 1, groups=v.shape[1])
        return F.silu(v[:, :, :T].transpose(1, 2))
    H, dk, dv = layer.num_heads, layer.head_k_dim, layer.head_v_dim
    q = pc(layer.q_proj, layer.q_conv1d).reshape(B, T, H, dk); k = pc(layer.k_proj, layer.k_conv1d).reshape(B, T, H, dk)
    v = pc(layer.v_proj, layer.v_conv1d).reshape(B, T, H, dv)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6); k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    la = -layer.A_log.exp() * F.softplus(layer.a_proj(x) + layer.dt_bias); beta = layer.b_proj(x).sigmoid()
    rec['beta'].append(beta.mean((0, 1)))
    if var == 'pos':
        g = torch.clamp(T0 / torch.arange(1, T + 1, dtype=torch.float32), max=1.0)[None, :, None]
    elif var == 'evid':
        c = beta.cumsum(1); g = torch.clamp(tau[None, None, :] / c, max=1.0); rec['c_end'].append(c[:, -1].mean(0))
    if var != 'base': beta = beta * g; la = la * g
    alpha = la.exp(); S = x.new_zeros(B, H, dk, dv); out = x.new_empty(B, T, H, dv)
    for t in range(T):
        S = alpha[:, t, :, None, None] * S; kt = k[:, t]
        pred = torch.einsum('bhk,bhkv->bhv', kt, S)
        S = S + beta[:, t, :, None, None] * kt[..., None] * (v[:, t] - pred)[:, :, None, :]
        out[:, t] = torch.einsum('bhk,bhkv->bhv', q[:, t], S) / dk ** 0.5
    gate = layer.g_proj(x).reshape(B, T, H, dv)
    o = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + layer.o_norm.eps); o = o * layer.o_norm.weight * F.silu(gate)
    return layer.o_proj(o.reshape(B, T, -1))

@torch.no_grad()
def run(m, y, var, taus):
    tok = torch.tensor(tokens(y), dtype=torch.float32); preds = []; rec = {'beta': [], 'c_end': []}
    for i in range(0, len(tok), 32):
        z = m.read_in(tok[i:i + 32])
        for li, b in enumerate(m.blocks):
            z = z + mixer(b.mixer, b.norm1(z), var, None if taus is None else taus[li], rec); z = z + b.mlp(b.norm2(z))
        preds.append(m.read_out(m.norm(z))[..., 0].double().numpy())
    return np.concatenate(preds), rec

def calibrate(m):
    _, y = sample(32, 1025, 555)
    _, rec = run(m, y, 'base', None)          # rec['beta']: one (H,) per layer per batch
    L = len(m.blocks); return [T0 * torch.stack(rec['beta'][li::L]).mean(0) for li in range(L)]

def exp8(m, taus, n=64, E=2048, R=256, P=512, scale=0.3, seed=8):
    """strong vs weak: identical except the early E steps of weak are scaled by `scale`
    (same least-squares estimate of a, evidence x scale^2). Then identical recent R steps, then packet A or B
    (P transitions, ending at the same observation). Response = mean |forecast_A - forecast_B| at the end."""
    g = np.random.default_rng(seed); a = g.uniform(-0.6, 0.6, n); tot = E + R + P
    y = np.zeros((n, tot + 1)); e = SIGMA * g.standard_normal((n, tot))
    for t in range(E + R): y[:, t + 1] = a * y[:, t] + e[:, t]
    yA, yB = y.copy(), y.copy(); eB = SIGMA * g.standard_normal((n, P))
    for t in range(E + R, tot):
        yA[:, t + 1] = (a + 0.3) * yA[:, t] + e[:, t]; yB[:, t + 1] = (a - 0.3) * yB[:, t] + eB[:, t - E - R]
    yB[:, -1] = yA[:, -1]                                     # packets end at the same observation
    seqs = {}
    for name, sc in (('strong', 1.0), ('weak', scale)):
        for pk, yy in (('A', yA), ('B', yB)):
            s = yy.copy(); s[:, :E + 1] *= sc; seqs[(name, pk)] = s
    out = {}
    for var in ('base', 'pos', 'evid'):
        r = {}; cdiag = {}
        for name in ('strong', 'weak'):
            pA, rec = run(m, seqs[(name, 'A')], var, taus); pB, _ = run(m, seqs[(name, 'B')], var, taus)
            r[name] = float(np.mean(np.abs(pA[:, -1] - pB[:, -1])))
            if var == 'evid': cdiag[name] = float(torch.stack(rec['c_end']).mean())
        out[var] = {'resp': r, 'reduction': 1 - r['strong'] / r['weak'], 'c_end': cdiag}
    rb = {}
    for name in ('strong', 'weak'):
        fA = bayes_forecast(None, seqs[(name, 'A')], [tot])[tot]; fB = bayes_forecast(None, seqs[(name, 'B')], [tot])[tot]
        rb[name] = float(np.mean(np.abs(fA - fB)))
    out['bayes'] = {'resp': rb, 'reduction': 1 - rb['strong'] / rb['weak']}
    return out

def long(m, taus, n=32, T=16384):
    a, y = sample(n, T + 1, 4242); res = {}
    marks = [512, 1024, 2048, 4096, 8192, 16384]
    bay = bayes_forecast(a, y, marks)
    j = np.arange(1, T + 1); orc = a[:, None] * y[:, 1:T + 1]
    for var in ('base', 'pos', 'evid'):
        p, _ = run(m, y, var, taus); err = (p - orc) ** 2
        res[var] = {t: float(err[:, (j > 0.75 * t) & (j <= t)].mean()) for t in marks}
    res['bayes_at_end'] = {t: float(np.mean((bay[t] - a * y[:, t]) ** 2)) for t in marks}
    return res

if __name__ == '__main__':
    mode, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
    m = ToyGDN()
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    # Some native baselines saved the training-only scalar used by lms_train.
    state.pop('logc', None)
    m.load_state_dict(state, strict=True)
    m.eval(); taus = calibrate(m)
    R = exp8(m, taus) if mode == 'exp8' else long(m, taus)
    Path(out).write_text(json.dumps(R, indent=1)); print(mode, ckpt, json.dumps(R)[:600])
