"""Read-only status and artifact fetch; never starts compute."""
import argparse,json,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import modal
from modal import config
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--download',action='store_true');a=p.parse_args()
 assert os.environ.get('MODAL_PROFILE')==config._profile=='alexander-tian'
 plan=json.loads((ROOT/'config/evaluation/gpu_batching_pilot_approved.json').read_text())
 control=ROOT/'outputs/forecast_reference_train_control'/plan['batch_name']
 calls=json.loads((control/'calls.json').read_text())
 volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
 def one(item):
  gpu,call_id=item;folder=control/'artifacts'/gpu;folder.mkdir(parents=True,exist_ok=True)
  prefix=f"gpu_batching_pilot/{plan['batch_name']}/{gpu}"
  row={'gpu':gpu}
  try:
   raw=b''.join(volume.read_file(prefix+'/manifest.json'));m=json.loads(raw)
   (folder/'manifest.json').write_bytes(raw)
   row.update(status=m['status'],gpu_actual=m['gpu_actual'],seconds=round(m['elapsed_seconds'],1),
              last=m['records'][-1] if m['records'] else None,error=m.get('error'))
   if a.download:
    for name in m['files']:
     if not (folder/name).exists():(folder/name).write_bytes(b''.join(volume.read_file(prefix+'/'+name)))
  except (FileNotFoundError,modal.exception.NotFoundError):row['status']='queued_or_initializing'
  try:
   call=modal.FunctionCall.from_id(call_id)
   graph=call.get_call_graph()
   row['server_status']=[node.status.name for node in graph]
   if any(node.status.name in ('TIMEOUT','FAILURE','TERMINATED') for node in graph):
    row['call_status']='failed'
    row['call_error']='Server reports '+','.join(row['server_status'])
    return row
   result=call.get(timeout=0)
   row['call_status']='finished';row['final_status']=result['status']
  except (modal.exception.TimeoutError, TimeoutError):row['call_status']='running_or_queued'
  except Exception as e:row['call_status']='failed';row['call_error']=type(e).__name__+': '+str(e)[:1500]
  return row
 with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,calls.items()))
 (control/'latest_status.json').write_text(json.dumps(rows,indent=2))
 for row in rows:print(json.dumps(row),flush=True)
if __name__=='__main__':main()
