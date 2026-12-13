"""Quick test: can a GDN whose update depends on accumulated evidence keep improving past its training length?
Small model: 2 layers x width 64 x 4 heads (key 16, value 32). Trained on 128-step AR(1) series, tested to 2048.
Arms (modified heads = heads 2,3 of every layer unless noted):
  base  : normal GDN
  pos   : no fading, beta * 1/(t+1)                      (position-based 1/t, reference)
  evid  : no fading, beta / (1 + c_{t-1}),  c = running sum of beta   (v1: evidence counter)
  gate  : ALL heads: beta and decay logits also see the memory (log|S|, log|S^T k|), learned, init = normal (v2)
  rls   : recursive least squares update with evidence matrix P (init p0*I, p0 learned), no fading   (v3)
Everything is trained with the same sequential recurrence (no shortcuts)."""
import argparse, json, math, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch import nn
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src')
from toy_ar1 import ToyGDN, sample, tokens, bayes_forecast
MOD = [2, 3]

class Model(ToyGDN):
    def __init__(self, arm):
        super().__init__(width=64, layers=2, heads=4, state=16)
        self.arm = arm
        self.gw = nn.Parameter(torch.zeros(2, 4, 2, 2))     # layer, head, (beta, decay), 2 memory features
        self.p0 = nn.Parameter(torch.zeros(2, 4))           # rls: softplus(0)=0.69 initial evidence scale

    def mixer(self, li, layer, x):
        B, T, _ = x.shape
        def pc(proj, conv):
            v = proj(x).transpose(1, 2)
            v = F.conv1d(v, conv.weight, conv.bias, padding=layer.conv_size - 1, groups=v.shape[1])
            return F.silu(v[:, :, :T].transpose(1, 2))
        H, dk, dv = layer.num_heads, layer.head_k_dim, layer.head_v_dim
        q = pc(layer.q_proj, layer.q_conv1d).reshape(B, T, H, dk); k = pc(layer.k_proj, layer.k_conv1d).reshape(B, T, H, dk)
        v = pc(layer.v_proj, layer.v_conv1d).reshape(B, T, H, dv)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6); k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        a_logit = layer.a_proj(x) + layer.dt_bias; A = layer.A_log.exp()
        b_logit = layer.b_proj(x)
        mod = torch.zeros(H, dtype=torch.bool); mod[MOD] = True
        S = x.new_zeros(B, H, dk, dv); c = x.new_zeros(B, H)
        P = (F.softplus(self.p0[li])[None, :, None, None] * torch.eye(dk)).expand(B, H, dk, dk).clone()
        outs = []
        for t in range(T):
            kt = k[:, t]; pred = torch.einsum('bhk,bhkv->bhv', kt, S)
            bl, al = b_logit[:, t], a_logit[:, t]
            if self.arm == 'gate':
                f = torch.stack([torch.log(1e-3 + S.flatten(2).norm(dim=-1)), torch.log(1e-3 + pred.norm(dim=-1))], -1)  # B,H,2
                bl = bl + (f * self.gw[li, :, 0]).sum(-1); al = al + (f * self.gw[li, :, 1]).sum(-1)
            beta = bl.sigmoid(); la = -A * F.softplus(al)
            if self.arm in ('pos', 'evid', 'rls'):
                la = torch.where(mod, torch.zeros_like(la), la)
            if self.arm == 'pos':
                beta = torch.where(mod, beta / (t + 2), beta)
            elif self.arm == 'evid':
                be = beta / (1 + c); c = c + beta; beta = torch.where(mod, be, beta)
            alpha = la.exp()
            S = alpha[..., None, None] * S
            pred = torch.einsum('bhk,bhkv->bhv', kt, S)
            upd = beta[..., None, None] * kt[..., None] * (v[:, t] - pred)[:, :, None, :]
            if self.arm == 'rls':
                Pk = torch.einsum('bhij,bhj->bhi', P, kt); den = 1 + (kt * Pk).sum(-1)
                g = Pk / den[..., None]
                rls_upd = g[..., None] * (v[:, t] - pred)[:, :, None, :]
                P = torch.where(mod[None, :, None, None], P - g[..., None] * Pk[:, :, None, :], P)
                upd = torch.where(mod[None, :, None, None], rls_upd, upd)
            S = S + upd
            outs.append(torch.einsum('bhk,bhkv->bhv', q[:, t], S) / dk ** 0.5)
        out = torch.stack(outs, 1)
        gate = layer.g_proj(x).reshape(B, T, H, dv)
        o = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + layer.o_norm.eps)
        o = o * layer.o_norm.weight * F.silu(gate)
        return layer.o_proj(o.reshape(B, T, -1))

    def forward(self, tok):
        z = self.read_in(tok)
        for li, b in enumerate(self.blocks):
            z = z + self.mixer(li, b.mixer, b.norm1(z)); z = z + b.mlp(b.norm2(z))
        return self.read_out(self.norm(z))[..., 0]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--arm'); ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--bench', action='store_true')
    ap.add_argument('--eval-from', metavar='CHECKPOINT', help='Score a saved model without fitting')
    a = ap.parse_args(); torch.set_num_threads(1); torch.manual_seed(a.seed)
    m = Model(a.arm); opt = torch.optim.Adam(m.parameters(), 1e-3); L, Bt = 128, 32
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 60) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
    t0 = time.time()
    train_steps = 0 if a.eval_from else (3 if a.bench else a.steps)
    for s in range(train_steps):
        _, y = sample(Bt, L + 1, 10_000_000 * a.seed + s)
        tok = torch.tensor(tokens(y[:, :L + 1]), dtype=torch.float32); tgt = torch.tensor(y[:, 2:L + 2], dtype=torch.float32)
        loss = ((m(tok) - tgt) ** 2).mean(); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if (s + 1) % 100 == 0: print(json.dumps({'step': s + 1, 'loss': round(loss.item(), 4), 'sec': round(time.time() - t0)}), flush=True)
    if a.bench: print(a.arm, 'sec/step', (time.time() - t0) / 3); sys.exit()
    from pathlib import Path
    Path('toyruns/su').mkdir(parents=True, exist_ok=True)
    if a.eval_from:
        m.load_state_dict(torch.load(a.eval_from, map_location='cpu', weights_only=True), strict=True)
    else:
        torch.save(m.state_dict(), f'toyruns/su/{a.arm}_s{a.seed}.pt')
    m.eval(); N, T, POS = 96, 2048, [128, 512, 1024, 2048]
    av, y = sample(N, T + 1, 31337); tok = torch.tensor(tokens(y[:, :T + 1]), dtype=torch.float32)
    with torch.no_grad(): pred = np.concatenate([m(tok[i:i + 32]).double().numpy() for i in range(0, N, 32)])
    bay = bayes_forecast(av, y, POS)
    R = {j: {'model': float(np.mean((pred[:, j - 1] - av * y[:, j]) ** 2)), 'bayes': float(np.mean((bay[j] - av * y[:, j]) ** 2))} for j in POS}
    print(a.arm, 'seed', a.seed, {j: (round(r['model'] * 1e4, 2), round(r['bayes'] * 1e4, 2)) for j, r in R.items()}, flush=True)
    if a.arm == 'rls': print('p0', F.softplus(m.p0).detach().numpy().round(2).tolist())
    if a.arm == 'gate': print('gate weights', m.gw.detach().numpy().round(3).tolist())
    json.dump(R, open(f'toyruns/su/{a.arm}_s{a.seed}.json', 'w'), indent=1)
