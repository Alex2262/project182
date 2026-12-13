"""Train-time beta schedule (LMS misadjustment test).
Arms:
  base  : normal GDN (identical to toy_ar1 training)
  fixed : heads 2,3 of every layer: alpha = 1 and beta <- beta / (t+1)   (fixed 1/t step)
  nodec : heads 2,3 of every layer: alpha = 1, beta unchanged           (control: same heads, no schedule)
  learn : every head: beta <- beta * c_h / (t + c_h), log c_h learned (init log-uniform 8..1e4), alpha learned
t = absolute token position (1-based). Schedule is a closed-form function of t, so it extends past training length."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from toy_ar1 import ToyGDN, sample, tokens, bayes_forecast, gdn_recurrent
from blocks import delta_rule_parallel

SCHED_HEADS = [2, 3]

LAM = {}
def mult_and_mask(arm, logc, T, H):
    t = torch.arange(1, T + 1, dtype=torch.float32)[:, None]
    mult = torch.ones(T, H); mask = torch.zeros(T, H, dtype=torch.bool)
    lam = torch.ones(T, H); LAM['lam'] = lam
    if arm == 'coupled':
        c = torch.clamp(16.0 / t[:, 0], max=1.0)
        for h in SCHED_HEADS:
            mult[:, h] = c; lam[:, h] = c
    if arm == 'fixed':
        for h in SCHED_HEADS:
            mult[:, h] = 1.0 / (t[:, 0] + 1); mask[:, h] = True
    elif arm == 'sched':                      # 1/t writes, forgetting left on
        for h in SCHED_HEADS:
            mult[:, h] = 1.0 / (t[:, 0] + 1)
    elif arm == 'nodec':
        for h in SCHED_HEADS:
            mask[:, h] = True
    elif arm == 'learn':
        c = logc.exp()[None, :]
        mult = c / (t + c)
    return mult, mask

def gdn_parallel(layer, x, mult, mask):
    b, t, _ = x.shape
    def pc(proj, conv):
        v = proj(x).transpose(1, 2)
        v = F.conv1d(v, conv.weight, conv.bias, padding=layer.conv_size - 1, groups=v.shape[1])
        return F.silu(v[:, :, :t].transpose(1, 2))
    q = pc(layer.q_proj, layer.q_conv1d).reshape(b, t, layer.num_heads, layer.head_k_dim)
    k = pc(layer.k_proj, layer.k_conv1d).reshape_as(q)
    v = pc(layer.v_proj, layer.v_conv1d).reshape(b, t, layer.num_heads, layer.head_v_dim)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    log_alpha = -layer.A_log.exp() * F.softplus(layer.a_proj(x) + layer.dt_bias)
    log_alpha = torch.where(mask[None], torch.zeros_like(log_alpha), log_alpha) * LAM['lam'][None]
    beta = layer.b_proj(x).sigmoid() * mult[None]
    out = delta_rule_parallel(q, k, v, log_alpha, beta)
    gate = layer.g_proj(x).reshape_as(out)
    out = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + layer.o_norm.eps)
    out = out * layer.o_norm.weight * F.silu(gate)
    return layer.o_proj(out.reshape(b, t, -1))

class SchedGDN(ToyGDN):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        L, H = len(self.blocks), 4
        g = torch.Generator().manual_seed(0)
        self.logc = nn.Parameter(math.log(8) + torch.rand(L, H, generator=g) * (math.log(1e4) - math.log(8)),
                                 requires_grad=(arm == 'learn'))
    def forward(self, tok):
        z = self.read_in(tok); T = tok.shape[1]
        for li, b in enumerate(self.blocks):
            mult, mask = mult_and_mask(self.arm, self.logc[li], T, 4)
            z = z + gdn_parallel(b.mixer, b.norm1(z), mult, mask)
            z = z + b.mlp(b.norm2(z))
        return self.read_out(self.norm(z))[..., 0]
    @torch.no_grad()
    def forward_rec(self, tok, extra=None):
        """extra(li, T) -> optional additional (T,H) beta multiplier applied on top (test-time probes)."""
        z = self.read_in(tok); T = tok.shape[1]
        for li, b in enumerate(self.blocks):
            mult, mask = mult_and_mask(self.arm, self.logc[li], T, 4)
            if extra is not None: mult = mult * extra(li, T)
            y, _ = gdn_recurrent(b.mixer, b.norm1(z), (mult, mask), False)
            z = z + y; z = z + b.mlp(b.norm2(z))
        return self.read_out(self.norm(z))[..., 0]

def train(arm, L, steps, seed, out, lr=1e-3, batch=64):
    torch.manual_seed(seed)
    m = SchedGDN(arm)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    warm = 200
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) *
                                            (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    t0 = time.time()
    for s in range(steps):
        a, y = sample(batch, L + 1, 10_000_000 * seed + s)
        tok = torch.tensor(tokens(y[:, :L + 1]), dtype=torch.float32)
        tgt = torch.tensor(y[:, 2:L + 2], dtype=torch.float32)
        loss = ((m(tok) - tgt) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if (s + 1) % 250 == 0:
            print(json.dumps({'step': s + 1, 'loss': loss.item(), 'sec': round(time.time() - t0)}), flush=True)
    torch.save(m.state_dict(), out)
    if arm == 'learn': print('c =', m.logc.exp().round().tolist(), flush=True)

def evaluate(m, n, T, positions, seed, extra=None):
    a, y = sample(n, T + 1, seed)
    tok = torch.tensor(tokens(y[:, :T + 1]), dtype=torch.float32)
    pred = np.concatenate([m.forward_rec(tok[i:i + 32], extra).double().numpy() for i in range(0, n, 32)])
    bay = bayes_forecast(a, y, positions)
    return {j: {'model': float(np.mean((pred[:, j - 1] - a * y[:, j]) ** 2)),
                'bayes': float(np.mean((bay[j] - a * y[:, j]) ** 2))} for j in positions}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True); ap.add_argument('--L', type=int, default=128)
    ap.add_argument('--steps', type=int, default=2500); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--check', action='store_true'); ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    if a.check:   # parallel vs recurrent agreement, at init
        torch.manual_seed(0); m = SchedGDN(a.arm); _, y = sample(4, 65, 5)
        tok = torch.tensor(tokens(y), dtype=torch.float32)
        with torch.no_grad(): print(a.arm, 'max |par-rec| =', (m(tok) - m.forward_rec(tok)).abs().max().item())
        sys.exit()
    train(a.arm, a.L, a.steps, a.seed, a.out, batch=a.batch)
