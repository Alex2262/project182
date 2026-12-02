import json,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];prep=root/'results/2026-11-30-cpu-predictor-audit';out=root/'results/2026-11-30-sensitivity-audit';p=json.loads((prep/'perturbation_plan.json').read_text());base=np.load(prep/'perturbations/base.npz')['values'];dirs={};pred=[];start=time.monotonic()
for c in p['cases']:
 name=c['direction_file']
 if name not in dirs:
  with np.load(prep/'perturbations'/name) as z:dirs[name]={k:z[k] for k in z.files}
 d=dirs[name];t=c['history'];y=base[:,:t+1].copy();idx=d['indices'];y[:,idx]=y[:,idx]+np.float32(c['sign']*c['epsilon'])*d[c['direction']];y=y.astype(float);x=y[:,:-1];z=y[:,1:];r=[]
 for half in (512,2048):
  w=np.exp(-np.log(2)*np.arange(t-1,-1,-1)/half);r.append(y[:,-1]*np.sum(x*z*w,axis=1)/np.sum(x*x*w,axis=1))
 pred.append(r)
assert np.isfinite(np.asarray(pred)).all()
np.savez_compressed(out/'classical_sensitivity.npz',half_lives=[512,2048],prediction=np.asarray(pred))
print('classical finite-response baselines saved',round(time.monotonic()-start,2),'seconds')
