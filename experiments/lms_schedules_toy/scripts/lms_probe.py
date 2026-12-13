"""Test-time probes on the trained 'fixed' arm: change beta only in the UNscheduled heads (0,1)."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lms_train import SchedGDN, evaluate
torch.set_num_threads(1)
m = SchedGDN('fixed'); m.load_state_dict(torch.load('toyruns/lms/fixed_s1.pt'), strict=False); m.eval()
name = sys.argv[1]
def extra(li, T):
    t = torch.arange(1, T + 1, dtype=torch.float32); s = torch.ones(T, 4)
    f = torch.full_like(t, 0.5) if name == 'half01' else torch.clamp(128 / t, max=1.0)
    s[:, 0] = f; s[:, 1] = f
    return s
POS = [128, 256, 512, 1024, 2048, 4096]
R = evaluate(m, 256, 4096, POS, seed=31337, extra=extra)
print(name, {k: round(v['model'] * 1e4, 2) for k, v in R.items()}, flush=True)
Path(f'toyruns/lms/probe_{name}.json').write_text(json.dumps(R, indent=1))
