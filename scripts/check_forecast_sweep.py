"""Read local Modal launcher events without starting remote work."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory');args=p.parse_args()
directory=Path(args.directory);plan=json.loads((directory/'approved_plan.json').read_text())
decoder=json.JSONDecoder();events=[]
for line in (directory/'launch.log').read_text().splitlines():
    while '{"event":' in line:
        line=line[line.index('{"event":'):]
        try:r,n=decoder.raw_decode(line);events.append(r);line=line[n:]
        except ValueError:break
rows=[]
for i,c in enumerate(plan['configs'],1):
    name=c['run_name'];t=c['training'];es=[r for r in events if r.get('run_name',r.get('run'))==name]
    tr=[r for r in es if r['event'] in ('training_progress','quick_validation','resume_verified')];ev=[r for r in es if r['event']=='evaluation_origin'];done=[r for r in es if r['event']=='completed']
    final=[r for r in ev if r['step']==t['steps']]
    rows.append(dict(run=i,batch=t['batch_size'],lr=t['learning_rate'],seed=t['seed'],
        status=done[-1]['status'] if done else 'evaluating' if ev else 'training' if tr else 'starting',
        step=t['steps'] if ev else tr[-1]['step'] if tr else 0,total=t['steps'],
        final_errors={r['origin']:r['full_error'] for r in final if r['origin'] in (512,16384)}))
print(json.dumps(rows,indent=2));(directory/'monitor_status.json').write_text(json.dumps(rows,indent=2)+'\n')
