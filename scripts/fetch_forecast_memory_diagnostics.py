"""Retrieve read-only diagnostic artifacts from the personal volume."""
import argparse,json,os,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import modal
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
 from modal import config
 assert os.environ.get('MODAL_PROFILE')==config._profile=='alexander-tian'
 root=ROOT/'outputs/forecast_reference_train_control'/a.batch;p=json.loads((root/'resolved_plan.json').read_text())
 v=modal.Volume.from_name('project182-artifacts',version=2,create_if_missing=False)
 def one(c):
  dest=root/'artifacts'/c['run_name'];dest.mkdir(parents=True,exist_ok=True)
  if (dest/'fetch_complete.json').exists():return json.loads((dest/'manifest.json').read_text())
  def get(name):
   raw=b''.join(v.read_file(f"forecast_reference_train/{c['run_name']}/{name}"))
   if name.endswith('.json'):json.loads(raw)
   if name in c['source_sha256']:assert hashlib.sha256(raw).hexdigest()==c['source_sha256'][name]
   temp=dest/(name+'.download');temp.write_bytes(raw);temp.replace(dest/name)
   return raw
  try:m=json.loads(get('manifest.json'))
  except (FileNotFoundError,modal.exception.NotFoundError):return {'run_name':c['run_name'],'status':'starting'}
  if m['status']=='finished':
   files=['reference.npz','predictions.npz','metrics.json','write_age.json','checks.json','geometry.json','gates.json','shared_inputs.json']+list(c['source_sha256'])
   for name in files:get(name)
   (dest/'fetch_complete.json').write_text(json.dumps({'files':files})+'\n')
  return m
 with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,p['configs']))
 (root/'latest_status.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps([{k:r[k] for k in ['run_name','status','condition','variant','completed_trace_series','trace_batch_start','elapsed_seconds','error'] if k in r} for r in rows]),flush=True)
if __name__=='__main__':main()
