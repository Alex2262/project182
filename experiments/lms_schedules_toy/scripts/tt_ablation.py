"""Test-time ablation on frozen, normally trained toy GDNs (all heads modified).
gamma(t) = min(1, T0/t), t = absolute token position.
  base         : unchanged
  beta_only    : beta *= gamma
  alpha1_only  : alpha = 1, beta unchanged
  alpha1_beta  : alpha = 1, beta *= gamma
  fade_only    : log(alpha) *= gamma  (forgetting rate weakened), beta unchanged
  coupled128/64: beta *= gamma and log(alpha) *= gamma   (Dhruv's coupled fix)
Also logs mean memory size ||S||_F (avg over heads, layers, series) at a few positions."""
import json, sys, torch, numpy as np, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src')
from toy_ar1 import ToyGDN, sample, tokens, bayes_forecast
torch.set_num_threads(1)
NORM_AT = [128, 1024, 4096]

def mixer(layer, x, variant, norms):
    B, T, _ = x.shape
    def pc(proj, conv):
        v = proj(x).transpose(1, 2)
        v = F.conv1d(v, conv.weight, conv.bias, padding=layer.conv_size - 1, groups=v.shape[1])
        return F.silu(v[:, :, :T].transpose(1, 2))
    H, dk, dv = layer.num_heads, layer.head_k_dim, layer.head_v_dim
    q = pc(layer.q_proj, layer.q_conv1d).reshape(B, T, H, dk); k = pc(layer.k_proj, layer.k_conv1d).reshape(B, T, H, dk)
    v = pc(layer.v_proj, layer.v_conv1d).reshape(B, T, H, dv)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6); k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    la = -layer.A_log.exp() * F.softplus(layer.a_proj(x) + layer.dt_bias)      # log alpha (B,T,H)
    beta = layer.b_proj(x).sigmoid()
    name, T0 = variant
    g = torch.clamp(T0 / torch.arange(1, T + 1, dtype=torch.float32), max=1.0)[None, :, None]
    if name in ('beta_only', 'alpha1_beta', 'coupled'): beta = beta * g
    if name in ('alpha1_only', 'alpha1_beta'): la = torch.zeros_like(la)
    if name in ('fade_only', 'coupled'): la = la * g
    alpha = la.exp()
    S = x.new_zeros(B, H, dk, dv); out = x.new_empty(B, T, H, dv)
    for t in range(T):
        S = alpha[:, t, :, None, None] * S
        kt = k[:, t]; pred = torch.einsum('bhk,bhkv->bhv', kt, S)
        S = S + beta[:, t, :, None, None] * kt[..., None] * (v[:, t] - pred)[:, :, None, :]
        out[:, t] = torch.einsum('bhk,bhkv->bhv', q[:, t], S) / dk ** 0.5
        if t + 1 in NORM_AT: norms[t + 1].append(S.flatten(2).norm(dim=-1).mean().item())
    gate = layer.g_proj(x).reshape(B, T, H, dv)
    o = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + layer.o_norm.eps)
    o = o * layer.o_norm.weight * F.silu(gate)
    return layer.o_proj(o.reshape(B, T, -1))

@torch.no_grad()
def run(m, tok, variant):
    norms = {p: [] for p in NORM_AT}
    z = m.read_in(tok)
    for b in m.blocks:
        z = z + mixer(b.mixer, b.norm1(z), variant, norms); z = z + b.mlp(b.norm2(z))
    return m.read_out(m.norm(z))[..., 0], norms

if __name__ == '__main__':
    ckpt, out = sys.argv[1], sys.argv[2]
    m = ToyGDN(); m.load_state_dict(torch.load(ckpt), strict=False); m.eval()
    N, T, POS = 96, 4096, [128, 1024, 2048, 4096]
    a, y = sample(N, T + 1, 31337); tok = torch.tensor(tokens(y[:, :T + 1]), dtype=torch.float32)
    bay = bayes_forecast(a, y, POS)
    variants = [('base', 1), ('beta_only', 128), ('alpha1_only', 128), ('alpha1_beta', 128),
                ('fade_only', 128), ('coupled', 128), ('coupled', 64)]
    R = {}
    for var in variants:
        preds, nr = [], {p: [] for p in NORM_AT}
        for i in range(0, N, 32):
            p, n = run(m, tok[i:i + 32], var); preds.append(p.double().numpy())
            for k_ in n: nr[k_] += n[k_]
        pred = np.concatenate(preds); key = var[0] if var[0] != 'coupled' else f'coupled{var[1]}'
        R[key] = {'err': {j: float(np.mean((pred[:, j - 1] - a * y[:, j]) ** 2)) for j in POS},
                  'norm': {p: float(np.mean(v)) for p, v in nr.items()}}
        print(key, {j: round(e * 1e4, 2) for j, e in R[key]['err'].items()}, 'norm', {p: round(v, 3) for p, v in R[key]['norm'].items()}, flush=True)
        Path(out).write_text(json.dumps(R, indent=1))
    R['bayes'] = {j: float(np.mean((bay[j] - a * y[:, j]) ** 2)) for j in POS}
    Path(out).write_text(json.dumps(R, indent=1))
