"""Fetch completed approved GDN final-head refit evaluations without launching remote compute."""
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
                    p=out/(name+'.download');p.write_bytes(raw);p.replace(out/name);return raw
                except (FileNotFoundError,modal.exception.NotFoundError):
                    if optional:return None
                    raise
                except (UnicodeDecodeError,json.JSONDecodeError,zipfile.BadZipFile,AssertionError):
                    if attempt==3:raise
                    time.sleep(attempt+1)
        raw=read('manifest.json',optional=True)
        if raw is None:return dict(run=c['run_name'],status='starting')
        m=json.loads(raw)
        if m['status']=='finished':
            for name in ['probe_reference.npz','probe_predictions.npz','probe_metrics.json','refit_weights.npz','fit_selection.json']+list(c['source_sha256']):read(name)
        return dict(run=c['run_name'],status=m['status'],error=m.get('error'),completed_series=m.get('completed_series',0),completed_fit_histories=m.get('completed_fit_histories',[]),elapsed_seconds=m.get('elapsed_seconds',0),native_reproduction_max_abs=m.get('native_reproduction_max_abs'))
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,plan['configs']))
    (control/'latest_status.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
