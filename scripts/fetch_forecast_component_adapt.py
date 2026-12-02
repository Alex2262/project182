"""Fetch personal Modal component adaptation artifacts; submits no compute."""
import argparse,hashlib,io,json,os,time,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);a=ap.parse_args()
    from modal import config
    assert os.environ.get('MODAL_PROFILE')==config._profile=='alexander-tian'
    control=ROOT/'outputs/forecast_reference_train_control'/a.batch
    plan=json.loads((control/'resolved_plan.json').read_text());volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
    def fetch(c):
        out=control/'artifacts'/c['run_name'];out.mkdir(parents=True,exist_ok=True)
        def read(name,optional=False):
            for attempt in range(4):
                try:
                    raw=b''.join(volume.read_file(f"forecast_reference_train/{c['run_name']}/{name}"))
                    if name.endswith('.json'):json.loads(raw)
                    if name.endswith('.npz'):
                        with zipfile.ZipFile(io.BytesIO(raw)) as z:
                            if z.testzip() is not None:raise zipfile.BadZipFile('CRC mismatch')
                    if name in c['source_sha256']:assert hashlib.sha256(raw).hexdigest()==c['source_sha256'][name]
                    p=out/(name+f'.{os.getpid()}.download');p.write_bytes(raw);p.replace(out/name);return raw
                except (FileNotFoundError,modal.exception.NotFoundError):
                    if optional:return None
                    raise
                except (UnicodeDecodeError,json.JSONDecodeError,zipfile.BadZipFile,AssertionError):
                    if attempt==3:raise
                    time.sleep(attempt+1)
        local=out/'manifest.json'
        if (out/'fetch_complete.json').exists():m=json.loads(local.read_text())
        else:
            raw=read('manifest.json',optional=True)
            if raw is None:return dict(run=c['run_name'],arm=c['arm'],seed=c['training']['seed'],status='starting',completed_steps=0)
            m=json.loads(raw)
            if m['status']=='finished':
                if c['kind']=='matched_baseline_evaluation':
                    files=['test_reference.npz','test_predictions.npz']
                else:
                    initial=c.get('resume_adaptation_step',0);final=c['adaptation']['steps']
                    files=['training.json','validation_reference.npz','test_reference.npz',f'test_step_{initial}.npz',f'test_step_{final}.npz']
                    files += [f'validation_step_{s}.npz' for s in [initial]+c['adaptation']['checkpoint_steps']]
                for name in files+list(c['source_sha256']):read(name)
                (out/'fetch_complete.json').write_text(json.dumps(dict(verified_files=files+list(c['source_sha256'])))+'\n')
        return dict(run=c['run_name'],arm=c['arm'],seed=c['training']['seed'],status=m['status'],completed_steps=m['completed_steps'],
            completed_series=m.get('completed_series'),
            error=m.get('error'),elapsed_seconds=m.get('elapsed_seconds'),validation=m.get('validation',{}),trainable_parameters=m.get('trainable_parameters'),
            memory_preservation_passed=all(all(x['layers_bitwise_equal']) for v in m.get('memory_checks',{}).values() for x in v) if c['arm'] in ['query','memory_output','final_mlp','joint_readout'] and m.get('memory_checks') else None)
    with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(fetch,plan['configs']))
    (control/'latest_status.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k!='validation'} for r in rows],indent=2))
if __name__=='__main__':main()
