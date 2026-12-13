"""Packet tests from the paper (section 3.3), scaled to the toy (trained on 128 steps):
  C1 short vs long prefix : prefix 128 or 2048, then packet A or B (128 transitions, same a, ending at the same value);
                            response size = gain x RMS(Bayes change); report long/short ratio
  C2 persistence          : after the long prefix + packet, 2048 identical steps; gain at delays 0, 128, 512, 2048
  C3 strong vs weak       : 2048-step histories with the same LS estimate of a (weak = early part scaled by 0.3)
                            and identical last 128 steps, then the packet; reduction = 100(1 - rho) (paper's appendix C)
Gain g = sum d_i b_i / sum b_i^2, d = model forecast difference B-A, b = Bayes difference.
Models: base, tt_coupled (coupled fix at test time on base, T0=128, all heads), fixed (trained: no fading + 1/t on heads 2,3),
        coupled (trained: paper eq.5 schedule on heads 2,3, T0=16, p=1)."""
import json, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src')
from toy_ar1 import tokens, bayes_forecast, SIGMA
from lms_train import SchedGDN, mult_and_mask, LAM
torch.set_num_threads(1)

def mixer(layer, x, M, mask, L):
    B, T, _ = x.shape
    def pc(proj, conv):
        v = proj(x).transpose(1, 2)
        v = F.conv1d(v, conv.weight, conv.bias, padding=layer.conv_size - 1, groups=v.shape[1])
        return F.silu(v[:, :, :T].transpose(1, 2))
    H, dk, dv = layer.num_heads, layer.head_k_dim, layer.head_v_dim
    q = pc(layer.q_proj, layer.q_conv1d).reshape(B, T, H, dk); k = pc(layer.k_proj, layer.k_conv1d).reshape(B, T, H, dk)
    v = pc(layer.v_proj, layer.v_conv1d).reshape(B, T, H, dv)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6); k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    la = -layer.A_log.exp() * F.softplus(layer.a_proj(x) + layer.dt_bias)
    la = torch.where(mask[None], torch.zeros_like(la), la) * L[None]
    beta = layer.b_proj(x).sigmoid() * M[None]; alpha = la.exp()
    S = x.new_zeros(B, H, dk, dv); out = x.new_empty(B, T, H, dv)
    for t in range(T):
        S = alpha[:, t, :, None, None] * S; kt = k[:, t]
        pred = torch.einsum('bhk,bhkv->bhv', kt, S)
        S = S + beta[:, t, :, None, None] * kt[..., None] * (v[:, t] - pred)[:, :, None, :]
        out[:, t] = torch.einsum('bhk,bhkv->bhv', q[:, t], S) / dk ** 0.5
    gate = layer.g_proj(x).reshape(B, T, H, dv)
    o = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + layer.o_norm.eps); o = o * layer.o_norm.weight * F.silu(gate)
    return layer.o_proj(o.reshape(B, T, -1))

def schedules(model_name, arm, m, li, T):
    M, mask = mult_and_mask(arm, m.logc[li], T, 4); L = LAM['lam'].clone()
    if model_name in ('tt_coupled', 'tt_coupled_half'):
        c = torch.clamp(128.0 / torch.arange(1, T + 1, dtype=torch.float32), max=1.0)[:, None].expand(T, 4).clone()
        if model_name == 'tt_coupled_half': c[:, :2] = 1.0          # only heads 2,3, like the trained schedule
        M = M * c; L = L * c
    return M, mask, L

@torch.no_grad()
def forecast(m, arm, model_name, y):
    tok = torch.tensor(tokens(y), dtype=torch.float32); outs = []
    for i in range(0, len(tok), 32):
        z = m.read_in(tok[i:i + 32]); T = z.shape[1]
        for li, b in enumerate(m.blocks):
            z = z + mixer(b.mixer, b.norm1(z), *schedules(model_name, arm, m, li, T)); z = z + b.mlp(b.norm2(z))
        outs.append(m.read_out(m.norm(z))[..., 0].double().numpy())
    return np.concatenate(outs)            # outs[:, j-1] forecasts y_{j+1} from y_0..y_j

def ar_path(g, a, y0, n_steps, sig=SIGMA):
    y = np.zeros((len(a), n_steps + 1)); y[:, 0] = y0
    for t in range(n_steps): y[:, t + 1] = a * y[:, t] + sig * g.standard_normal(len(a))
    return y

def bayes_at(y, j):  # Bayes forecast of y_{j+1} given y_0..y_j
    return bayes_forecast(None, y, [j])[j]

def gain(d, b): return float((d * b).sum() / (b * b).sum())

def run(model_name, ckpt, n=96, P=128, SHORT=128, LONG=2048, CONT=2048, seed=11):
    arm = {'base': 'base', 'tt_coupled': 'base', 'tt_coupled_half': 'base', 'fixed': 'fixed', 'coupled': 'coupled'}[model_name]
    m = SchedGDN(arm); m.load_state_dict(torch.load(ckpt), strict=False); m.eval()
    g = np.random.default_rng(seed); a = g.uniform(-0.9, 0.9, n); R = {}
    # ---- C1 + C2
    resp = {}
    for name, pre in (('short', SHORT), ('long', LONG)):
        y = ar_path(g, a, 0.0, pre)
        pA = ar_path(g, a, y[:, -1], P); pB = ar_path(g, a, y[:, -1], P); pB[:, -1] = pA[:, -1]
        cont = ar_path(g, a, pA[:, -1], CONT if name == 'long' else 0)
        sA = np.concatenate([y, pA[:, 1:], cont[:, 1:]], 1); sB = np.concatenate([y, pB[:, 1:], cont[:, 1:]], 1)
        fA, fB = forecast(m, arm, model_name, sA), forecast(m, arm, model_name, sB)
        j0 = pre + P; delays = [0] if name == 'short' else [0, 128, 512, 2048]
        gs = {}
        for dl in delays:
            j = j0 + dl; d = fB[:, j - 1] - fA[:, j - 1]; b = bayes_at(sB, j) - bayes_at(sA, j)
            gs[dl] = gain(d, b)
            if dl == 0: resp[name] = gs[0] * float(np.sqrt(np.mean(b ** 2))); resp[name + '_bayes'] = float(np.sqrt(np.mean(b ** 2)))
        R['gain_' + name] = gs
    R['C1_long_over_short'] = resp['long'] / resp['short']; R['C1_bayes_long_over_short'] = resp['long_bayes'] / resp['short_bayes']
    # ---- C3 strong vs weak (weak = early part scaled by 0.3: same LS estimate, less evidence)
    E, Rr = LONG, P
    y = ar_path(g, a, 0.0, E + Rr)
    pA = ar_path(g, a, y[:, -1], P); pB = ar_path(g, a, y[:, -1], P); pB[:, -1] = pA[:, -1]
    D, Bw = {}, {}
    for name, sc in (('strong', 1.0), ('weak', 0.3)):
        h = y.copy(); h[:, :E + 1] *= sc
        sA = np.concatenate([h, pA[:, 1:]], 1); sB = np.concatenate([h, pB[:, 1:]], 1); j = E + Rr + P
        D[name] = forecast(m, arm, model_name, sB)[:, j - 1] - forecast(m, arm, model_name, sA)[:, j - 1]
        Bw[name] = bayes_at(sB, j) - bayes_at(sA, j)
    rho = (D['strong'] * Bw['weak']).sum() / (D['weak'] * Bw['weak']).sum()
    rho_b = (Bw['strong'] * Bw['weak']).sum() / (Bw['weak'] * Bw['weak']).sum()
    R['C3_reduction'] = float(100 * (1 - rho)); R['C3_bayes_reduction'] = float(100 * (1 - rho_b))
    return R

if __name__ == '__main__':
    name, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
    if name == 'check':   # recurrent mixer vs parallel training forward for the coupled arm
        m = SchedGDN('coupled'); _, yy = None, ar_path(np.random.default_rng(0), np.full(4, .5), 0., 100)
        tok = torch.tensor(tokens(yy), dtype=torch.float32)
        with torch.no_grad(): print('max|rec-par|', np.abs(forecast(m, 'coupled', 'coupled', yy) - m(tok).double().numpy()).max()); sys.exit()
    R = run(name, ckpt); json.dump(R, open(out, 'w'), indent=1); print(name, ckpt, json.dumps(R))
