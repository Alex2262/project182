"""Fine-tune the original toy GDN (trained on 128 steps) on 512-step series.
  ka  : only keys (k_proj, k_conv1d) and fading params (a_proj, A_log, dt_bias) trainable
  full: everything trainable
Same data, steps and learning rate for both."""
import json, math, sys, time, torch
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src')
from toy_ar1 import ToyGDN, sample, tokens
arm, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(1); torch.manual_seed(0)
m = ToyGDN(); m.load_state_dict(torch.load('toyruns/gdn_L128_s1.pt'))
KA = ('k_proj', 'k_conv1d', 'a_proj', 'A_log', 'dt_bias')
for n, p in m.named_parameters():
    p.requires_grad = arm == 'full' or any(f'mixer.{x}' in n for x in KA)
params = [p for p in m.parameters() if p.requires_grad]
print(arm, 'trainable params', sum(p.numel() for p in params), flush=True)
opt = torch.optim.Adam(params, 3e-4); L, B = 512, 16
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
t0 = time.time()
for s in range(steps):
    _, y = sample(B, L + 1, 77_000_000 + s)
    tok = torch.tensor(tokens(y[:, :L + 1]), dtype=torch.float32); tgt = torch.tensor(y[:, 2:L + 2], dtype=torch.float32)
    loss = ((m(tok) - tgt) ** 2).mean(); opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
    if s < 3 or (s + 1) % 50 == 0: print(json.dumps({'step': s + 1, 'loss': round(loss.item(), 4), 'sec': round(time.time() - t0, 1)}), flush=True)
torch.save(m.state_dict(), out)
