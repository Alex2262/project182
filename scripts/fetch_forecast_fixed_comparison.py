"""Read-only download of the approved fixed-cohort baseline evaluations."""
import argparse,json,os,io,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import modal
from modal import config
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--batch',required=True);a=p.parse_args()
 assert os.environ.get('MODAL_PROFILE')==config._profile=='alexander-tian'
 control=ROOT/'outputs/forecast_reference_train_control'/a.batch;plan=json.loads((control/'resolved_plan.json').read_text())
 v=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
 def one(c):
  out=control/'artifacts'/c['run_name'];out.mkdir(parents=True,exist_ok=True)
  def read(name):
   raw=b''.join(v.read_file(f"forecast_reference_train/{c['run_name']}/{name}"))
   if name.endswith('.json'):json.loads(raw)
   if name.endswith('.npz'):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:assert z.testzip() is None
   tmp=out/(name+'.download');tmp.write_bytes(raw);tmp.replace(out/name)
   return raw
  if (out/'fetch_complete.json').exists():m=json.loads((out/'manifest.json').read_text())
  else:
   try:m=json.loads(read('manifest.json'))
   except (FileNotFoundError,modal.exception.NotFoundError):return {'run':c['run_name'],'status':'queued_or_starting'}
   assert m['config']==c
   if m['status']=='finished':
    files=['test_reference.npz','test_predictions.npz']+list(c['source_sha256'])
    for f in files:read(f)
    (out/'fetch_complete.json').write_text(json.dumps({'files':files}))
  return {k:m[k] for k in ['run_name','status','completed_series','elapsed_seconds','error'] if k in m}
 with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,plan['configs']))
 (control/'latest_status.json').write_text(json.dumps(rows,indent=2))
 for r in rows:print(r.get('run_name',r.get('run')).replace(a.batch+'_',''),r['status'],r.get('completed_series',0),r.get('error',''))
if __name__=='__main__':main()
