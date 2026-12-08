"""CPU: our training-stream hash per seed vs Alex's, and canonical theta/query hashes vs protocol."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from forecast_fixed512_data import FixedTrainingStream
from forecast_data import sample_streams
root = Path(__file__).resolve().parents[2]
p = json.loads((root / 'config/evaluation/ar1_comparison_v1.json').read_text())
d = sample_streams(p['series_seed'], p['series_count'], max(p['histories']))
h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print(json.dumps(dict(numpy=np.__version__, theta_ok=h(d['theta']) == p['reference_array_sha256']['theta'],
                      query_ok=h(d['values'][:, p['histories']]) == p['reference_array_sha256']['query'])), flush=True)
del d
for seed, eff, want in [(185, 410300000, '5791f1b914df6b62defd024aa086a23d221d7ae465ec38933c280ea1895a61e7')]:
    t = time.time(); s = FixedTrainingStream(eff, 512)
    for _ in range(2500):
        s.batch(256)
    print(json.dumps(dict(seed=seed, ours=s.digest.hexdigest(), alex=want, match=s.digest.hexdigest() == want,
                          series=s.series_consumed, seconds=time.time() - t)), flush=True)
