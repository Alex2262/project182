"""Evaluate trained arms to 4096 on fresh series (seed 31337, 256 series)."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lms_train import SchedGDN, evaluate
torch.set_num_threads(1)
arm, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
m = SchedGDN(arm); m.load_state_dict(torch.load(ckpt), strict=False); m.eval()
POS = [128, 1024, 2048, 4096]
R = evaluate(m, int(sys.argv[4]) if len(sys.argv) > 4 else 256, 4096, POS, seed=31337)
print(arm, {k: (round(v['model'] * 1e4, 2), round(v['bayes'] * 1e4, 2)) for k, v in R.items()}, flush=True)
Path(out).write_text(json.dumps(R, indent=1))
