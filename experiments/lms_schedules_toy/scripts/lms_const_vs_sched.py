"""Misadjustment test on the trained toy GDN (no training).
Slow heads get beta x constant c (1, 1/2, 1/4) or beta x min(1, T0/t).
Pure constant-step misadjustment predicts: constant c lowers the late plateau roughly in proportion to c
but leaves it flat; a 1/t schedule makes it keep falling."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from toy_ar1 import ToyGDN, evaluate
torch.set_num_threads(1)
m = ToyGDN(); m.load_state_dict(torch.load('toyruns/gdn_L128_s1.pt')); m.eval()
slow = [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 3)]
def mk(fac_fn):
    def f(li, T):
        t = torch.arange(1, T + 1, dtype=torch.float32); fac = fac_fn(t)
        s = torch.ones(T, 4)
        for (l, h) in slow:
            if l == li: s[:, h] = fac
        return s
    return f
arms = {'c1': None,
        'c0.5': mk(lambda t: torch.full_like(t, 0.5)),
        'c0.25': mk(lambda t: torch.full_like(t, 0.25)),
        'c0.125': mk(lambda t: torch.full_like(t, 0.125)),
        'T0_256': mk(lambda t: torch.clamp(256 / t, max=1.0))}
POS = [128, 256, 512, 1024, 2048, 4096]
R = {}
for name in sys.argv[1].split(','):
    R[name] = evaluate(m, 256, 4096, POS, arms[name], seed=31337)
    print(name, {k: (round(v['model'] * 1e4, 2), round(v['bayes'] * 1e4, 2)) for k, v in R[name].items()}, flush=True)
Path(sys.argv[2]).write_text(json.dumps(R, indent=1))
