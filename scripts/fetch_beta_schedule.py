"""Fetch the approved beta-schedule worker's artifacts; never submits work."""
import argparse,json,os,io,zipfile
from pathlib import Path
import modal
from modal import config
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batch',required=True);args=parser.parse_args()
    assert os.environ.get('MODAL_PROFILE')==config._profile=='alexander-tian'
    control=ROOT/'outputs/forecast_reference_train_control'/args.batch
    plan=json.loads((control/'resolved_plan.json').read_text())
    out=control/'artifacts';out.mkdir(exist_ok=True)
    volume=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
    def read(name):
        content=b''.join(volume.read_file(f'beta_schedule/{args.batch}/{name}'))
        if name.endswith('.json'):json.loads(content)
        if name.endswith('.npz'):
            with zipfile.ZipFile(io.BytesIO(content)) as archive:assert archive.testzip() is None
        tmp=out/(name+'.download');tmp.write_bytes(content);tmp.replace(out/name)
        return content
    try:state=json.loads(read('manifest.json'))
    except (FileNotFoundError,modal.exception.NotFoundError):print('queued_or_starting');return
    assert state['plan']==plan
    count=len(state['completed']);marker=out/'fetch_state.json';previous=json.loads(marker.read_text()) if marker.exists() else {}
    if count!=previous.get('completed',-1) or state['status']=='finished':
        if state.get('verified_reference_hashes'):read('reference.npz')
        for seed in sorted({r['seed'] for r in state['completed']}):
            read(f's{seed}_predictions.npz');read(f's{seed}_selection.json')
        if state['status']=='finished':
            for name in plan['source_sha256']:read(name)
        marker.write_text(json.dumps(dict(completed=count,status=state['status'])))
    print(json.dumps(dict(status=state['status'],completed=count,progress=state.get('progress'),selection={k:[r['selected_heads'] for r in rows] for k,rows in state['selection'].items()},elapsed_seconds=round(state['elapsed_seconds']),error=state.get('error'))),flush=True)

if __name__=='__main__':main()
