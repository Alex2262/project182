"""Read-only monitor and artifact fetch for the explicitly submitted audit call."""
import json,time,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
p=json.loads((ROOT/(sys.argv[1] if len(sys.argv)>1 else 'outputs/sensitivity_audit/approved_plan.json')).read_text());control=ROOT/'outputs/forecast_reference_train_control'/p['batch_name']
call=modal.FunctionCall.from_id(json.loads((control/'calls.json').read_text())['audit'])
v=modal.Volume.from_name('project182-artifacts',create_if_missing=False,version=2)
out=ROOT/'results/2026-11-30-sensitivity-audit/raw';out.mkdir(parents=True,exist_ok=True)
remote='sensitivity_audit/'+p['batch_name'];last=None;fetched=set()
while True:
    done=False
    try:
        raw=b''.join(v.read_file(remote+'/manifest.json'));m=json.loads(raw);(out/'manifest.json').write_bytes(raw);(out/f"manifest_{p['batch_name']}.json").write_bytes(raw)
        key=(m['status'],m.get('active'),m.get('case_progress'),len(m['completed']))
        if key!=last:print(json.dumps(dict(status=key[0],active=key[1],cases=key[2],completed=key[3],seconds=round(m['elapsed_seconds']),error=m.get('error'))),flush=True);last=key
        for c in m['completed']:
            f=out/(c['label']+'.npz')
            if c['label'] not in fetched:
                f.write_bytes(b''.join(v.read_file(remote+'/'+f.name)));fetched.add(c['label'])
        done=m['status'] in ('finished','stopped')
    except Exception as e:print('monitor:',type(e).__name__,str(e)[:200],flush=True)
    try:
        result=call.get(timeout=0);done=True
        (out/'call_result.json').write_text(json.dumps(result,indent=2))
    except TimeoutError:pass
    except Exception as e:
        print('call:',type(e).__name__,str(e)[:500],flush=True)
        (out/'call_error.json').write_text(json.dumps(dict(type=type(e).__name__,error=str(e))));done=True
    if done:
        # Fetch final committed manifest and any partial predictions as well.
        try:
            raw=b''.join(v.read_file(remote+'/manifest.json'));(out/'manifest.json').write_bytes(raw);(out/f"manifest_{p['batch_name']}.json").write_bytes(raw);m=json.loads(raw)
            for cp in p['checkpoints']:
                f=out/(cp['label']+'.npz')
                if not f.exists():
                    try:f.write_bytes(b''.join(v.read_file(remote+'/'+f.name)))
                    except FileNotFoundError:pass
        except Exception as e:print('final fetch:',repr(e),flush=True)
        print('monitor finished',flush=True);break
    time.sleep(30)
