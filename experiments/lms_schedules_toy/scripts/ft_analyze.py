"""Compare base vs fine-tuned toys: long-history error and forgetting decomposition (fading vs overwriting)."""
import json, sys, numpy as np, torch
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src')
from toy_ar1 import ToyGDN, sample, tokens, evaluate
torch.set_num_threads(1)
name, ckpt = sys.argv[1], sys.argv[2]
m = ToyGDN(); m.load_state_dict(torch.load(ckpt)); m.eval()
R = {'error': {k: v for k, v in evaluate(m, 96, 4096, [128, 512, 1024, 2048, 4096], seed=31337).items()}}
a, y = sample(16, 4097, 4242); tok = torch.tensor(tokens(y), dtype=torch.float32)
_, logs = m.forward_recurrent(tok, log=True)
def half(c):
    i = np.where(c < 0.5)[0]; return int(i[0]) + 1 if len(i) else 2561
D = {}
for li, lg in enumerate(logs):
    k, al, be = lg['k'], lg['alpha'], lg['beta']
    for h in range(k.shape[2]):
        fs, os_ = [], []
        for s0 in (512, 1024, 1536):
            u = k[:, s0, h].clone(); fade = torch.ones(k.shape[0]); fc, oc = [], []
            for tau in range(s0 + 1, s0 + 2561):
                fade = fade * al[:, tau, h]; kt = k[:, tau, h]
                u = u - be[:, tau, h, None] * (u * kt).sum(-1, keepdim=True) * kt
                fc.append(fade.mean().item()); oc.append(u.norm(dim=-1).mean().item())
            fs.append(fc); os_.append(oc)
        f, o = np.mean(fs, 0), np.mean(os_, 0)
        kk = (k[:, 600:3600:100, h] @ k[:, 600:3600:100, h].transpose(-1, -2)).abs()
        ov = (kk.sum((-1, -2)) - kk.diagonal(dim1=-2, dim2=-1).sum(-1)) / (kk.shape[-1] * (kk.shape[-1] - 1))
        kc = (k[:, 1001:3000, h] * k[:, 1000:2999, h]).sum(-1).abs().mean()      # overlap of consecutive keys
        D[f'L{li}H{h}'] = {'alpha': float(al[:, 100:, h].mean()), 'beta': float(be[:, 100:, h].mean()),
                           'key_overlap': float(ov.mean()), 'consec_overlap': float(kc),
                           'half_fade': half(f), 'half_overwrite': half(o), 'half_total': half(f * o)}
R['decomp'] = D
json.dump(R, open(f'toyruns/ft/analysis_{name}.json', 'w'), indent=1)
print(name, {k: round(v['model'] * 1e4, 2) for k, v in R['error'].items()}, flush=True)
