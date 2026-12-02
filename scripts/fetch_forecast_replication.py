"""Read-only artifact download for approved nonlinear and swap runs."""
import argparse,json,os,time,io,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import modal
ROOT=Path(__file__).resolve().parents[1]
def main():
 a=argparse.ArgumentParser();a.add_argument('--batch',required=True);a.add_argument('--manifests-only',action='store_true');args=a.parse_args()
 from modal import config
 assert os.environ.get('MODAL_PROFILE')==config._profile=='alexander-tian'
 control=ROOT/'outputs/forecast_reference_train_control'/args.batch;plan=json.loads((control/'resolved_plan.json').read_text())
 volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
 def one(c):
  out=control/'artifacts'/c['run_name'];out.mkdir(parents=True,exist_ok=True)
  def read(name,optional=False):
   for attempt in range(4):
    try:
     raw=b''.join(volume.read_file(f"forecast_reference_train/{c['run_name']}/{name}"))
     if name.endswith('.json'):json.loads(raw)
     if name.endswith('.npz'):
      with zipfile.ZipFile(io.BytesIO(raw)) as z:assert z.testzip() is None
     p=out/(name+f'.{os.getpid()}.download');p.write_bytes(raw);p.replace(out/name);return raw
    except (FileNotFoundError,modal.exception.NotFoundError):
     if optional:return None
     raise
    except (UnicodeDecodeError,json.JSONDecodeError,zipfile.BadZipFile,AssertionError):
     if attempt==3:raise
     time.sleep(1)
  if (out/'fetch_complete.json').exists():m=json.loads((out/'manifest.json').read_text())
  else:
   raw=read('manifest.json',True)
   if raw is None:return dict(run=c['run_name'],status='queued_or_starting')
   m=json.loads(raw)
   if m['status']=='finished' and not args.manifests_only:
    if c.get('kind')=='parameter_swaps':files=['reference.npz']+[f'{v}.npz' for v in m['completed_variants']]
    else:
     files=['test_reference.npz']+[f'test_step_{s}.npz' for s in m['test']]
     if c['arm']!='transformer_eval':files+=['training.json','validation_reference.npz']+[f'validation_step_{s}.npz' for s in m['validation']]
     if c['arm']=='keys_scalar':files+=[f'swap_{v}.npz' for v in m['swaps']]
    for n in files+list(c['source_sha256']):read(n)
    (out/'fetch_complete.json').write_text(json.dumps(dict(files=files)))
  row={k:m[k] for k in ['run_name','status','completed_steps','evaluation_series','variant','completed_variants','elapsed_seconds','error'] if k in m}
  graph_path=control/'call_graph_status.json'
  if graph_path.exists() and m['status']!='finished':
   graphs=json.loads(graph_path.read_text()).get(c['run_name'],[])
   if any(g['status']=='FAILURE' for g in graphs):row['status']='worker_crashed';row['remote_call_status']='FAILURE'
  return row
 with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,plan['configs']))
 (control/'latest_status.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
