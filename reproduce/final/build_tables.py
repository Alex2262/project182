"""Generate appendix tables directly from bundled numerical records."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'; T=ROOT/'tables'

def read(name):return list(csv.DictReader((D/name).open()))
def pick(rows,**kw):return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]

SURVEY_FAMILIES = ('delta_net','gated_deltanet','kda','gated_deltanet2','iso_kdn')

def survey_rows():
    """Read the initial survey and, when complete, its independent third-seed replication."""
    initial = read('survey.csv')
    folder = D / 'survey_replication'
    if not folder.is_dir():
        return initial
    return initial + survey_replication_rows(folder)

def survey_replication_rows(folder):
    manifest = json.loads((folder / 'manifest.json').read_text())
    ordinary_hashes = json.loads((D / 'ordinary_protocol.json').read_text())['reference_array_sha256']
    response_hashes = json.loads((D / 'response_protocol.json').read_text())['input_hashes']
    if manifest['ordinary_reference_sha256'] != ordinary_hashes:
        raise ValueError('The replicated survey uses a different evaluation cohort')
    with np.load(D / 'ordinary_reference.npz') as reference:
        for name,expected in ordinary_hashes.items():
            if hashlib.sha256(reference[name].tobytes()).hexdigest() != expected:
                raise ValueError(f'Canonical reference hash mismatch for {name}')
        oracle,histories = reference['oracle'],reference['histories']
    with np.load(D / 'packet_reference.npz') as packet_ref:
        ref=packet_ref['bayes'][:,:2,1,:]-packet_ref['bayes'][:,:2,0,:]
    expected_conditions = {(m,length) for m in SURVEY_FAMILIES for length in (512,4096)}
    expected_conditions.add(('transformer',512))
    conditions = set()
    training_streams = {512:set(), 4096:set()}
    rows = []
    for run in manifest['runs']:
        model,length,seed = run['model'],run['train_length'],run['seed']
        path=folder/run['file']
        if (model,length) in conditions or seed!=187 or run['training_positions']!=327680000 or run['steps']!=2500:
            raise ValueError(f'Duplicate condition or invalid training recipe in {path}')
        conditions.add((model,length))
        if hashlib.sha256(path.read_bytes()).hexdigest()!=run['prediction_sha256']:
            raise ValueError(f'Prediction file has changed: {path}')
        def add(metric,position,value):
            rows.append(dict(model=model,train_length=length,seed=seed,metric=metric,
                             position=int(position),estimate=float(value)))
        with np.load(path,allow_pickle=False) as f:
            if model=='transformer':
                if int(f['completed_series'])!=len(oracle):
                    raise ValueError('Incomplete Transformer reference')
                ordinary=f['prediction'].astype(float)
            else:
                training_streams[length].add(run['training_data_sha256'])
                meta=json.loads(f['metadata'].item())
                if (meta['model'],meta['train_length'],meta['seed'])!=(model,length,seed) or meta['checkpoint_sha256']!=run['checkpoint_sha256'] or meta['input_hashes']!=response_hashes:
                    raise ValueError(f'Checkpoint or protocol mismatch: {path}')
                np.testing.assert_array_equal(f['histories'],histories)
                np.testing.assert_array_equal(f['levels'],['low','high'])
                np.testing.assert_array_equal(f['branches'],['original','alternative'])
                np.testing.assert_array_equal(f['delays'],[0,8192])
                order=np.argsort(f['series_ids'])
                np.testing.assert_array_equal(f['series_ids'][order],np.arange(len(oracle)))
                ordinary=f['ordinary'][order].astype(float)
                packet=f['packet'][order].astype(float)
                if packet.shape!=(len(oracle),2,2,2) or not np.isfinite(packet).all():
                    raise ValueError(f'Incomplete packet evaluation for {path}')
                delta=packet[:,:,1,:]-packet[:,:,0,:]
                for j,lag in enumerate((0,8192)):
                    error = np.sum((delta[:,:,j]-ref[:,:,j])**2,axis=0) / np.sum(ref[:,:,j]**2,axis=0)
                    add('relative_response_mse',lag,error.mean())
                    add('strong_prior_gain',lag,np.sum(delta[:,1,j]*ref[:,1,j])/np.sum(ref[:,1,j]**2))
                add('attenuation_ratio',0,np.sum(delta[:,1,0]*ref[:,0,0])/np.sum(delta[:,0,0]*ref[:,0,0]))
        if ordinary.shape!=oracle.shape or not np.isfinite(ordinary).all():
            raise ValueError(f'Incomplete ordinary evaluation for {path}')
        for history,mse in zip(histories,np.mean((ordinary-oracle)**2,axis=0)):
            add('oracle_mse',history,mse)
    if conditions!=expected_conditions or any(len(s)!=1 for s in training_streams.values()):
        raise ValueError('The third-seed condition grid or training streams are incomplete')
    return rows
def table(name,caption,header,body,cols):
    s='\\begin{table}[htbp]\n\\centering\\small\n\\caption{'+caption+'}\n\\begin{tabular}{'+cols+'}\\toprule\n'
    s+=' & '.join(header)+'\\\\\\midrule\n'
    s+='\n'.join(' & '.join(map(str,r))+'\\\\' for r in body)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (T/(name+'.tex')).write_text(s)

def adaptation_context_table(means):
    """Format the matched full and restricted fine-tuning endpoints at 64k."""
    lines = [
        r'\begin{tabular}{@{}lrrr@{}}\toprule',
        r'Fine-tuning history & Updates & Full model & Keys and decay \\\midrule',
    ]
    for name, history, steps in [
        ('8k_250', '8k', '250'), ('l4096', '4k', '1,000'),
        ('l8192', '8k', '1,000'), ('l16384', '16k', '1,000'),
    ]:
        full = means['full_' + name] * 1e5
        restricted = means['key_alpha_' + name] * 1e5
        lines.append(f'{history} & {steps} & {full:.2f} & {restricted:.2f} ' + r'\\')
        if name == '8k_250':
            lines.append(r'\addlinespace')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    return '\n'.join(lines) + '\n'

def survey_endpoint_table():
    endpoint = pick(survey_rows(), metric='oracle_mse', position=65536)
    labels = [('delta_net','DeltaNet'), ('gated_deltanet','GDN'),
              ('kda','KDA'), ('gated_deltanet2','GDN-2'),
              ('iso_kdn','Iso-KDN'), ('transformer','Transformer')]
    seeds = sorted({int(r['seed']) for r in endpoint if r['model'] in SURVEY_FAMILIES})
    n=len(seeds)
    lines = [r'\begin{tabular}{@{}l'+'r'*(2*n)+r'@{}}\toprule',
             rf' & \multicolumn{{{n}}}{{c}}{{512-step training}} & \multicolumn{{{n}}}{{c}}{{4k-step training}}\\',
             rf'\cmidrule(lr){{2-{1+n}}}\cmidrule(l){{{2+n}-{1+2*n}}}',
             ' & '.join(['Model']+[f'Seed {seed}' for seed in seeds]*2)+r'\\\midrule']
    for model, label in labels:
        entries = []
        for length in (512, 4096):
            for seed in seeds:
                if (model,length,seed)==('transformer',4096,187):
                    entries.append(r'\textemdash{}')
                    continue
                value, = pick(endpoint, model=model, train_length=length, seed=seed)
                scaled = 1e4 * float(value['estimate'])
                entries.append(f'{scaled:.2f}' if scaled < 100 else f'{scaled:.1f}')
        lines.append(' & '.join([label] + entries) + r'\\')
    return '\n'.join(lines + [r'\bottomrule\end{tabular}']) + '\n'

def main():
    T.mkdir(exist_ok=True)
    schedule = D / 'schedule_packet_replication'
    if schedule.exists():
        from schedule_table import render
        (T / 'schedule_packets.tex').write_text(render(schedule))
    (T/'survey_endpoints.tex').write_text(survey_endpoint_table())
    endpoints = pick(read('adaptation_context.csv'), history=65536)
    means = {name: np.mean([float(r['oracle_mse']) for r in pick(endpoints, condition=name)])
             for name in {r['condition'] for r in endpoints}}
    (T/'adaptation_context.tex').write_text(adaptation_context_table(means))
    r=survey_rows();body=[]
    for model,label in [('delta_net','DeltaNet'),('gated_deltanet','GDN'),('kda','KDA'),('gated_deltanet2','GDN-2'),('iso_kdn','Iso-KDN')]:
        for length in [512,4096]:
            vals=[]
            for metric,pos in [('oracle_mse',65536),('relative_response_mse',0),('relative_response_mse',8192)]:
                v=pick(r,model=model,train_length=length,metric=metric,position=pos)
                vals.append(' / '.join(f"{float(x['estimate']):.3g}" for x in sorted(v,key=lambda x:int(x['seed']))))
            body.append([label,f'{length:,}',*vals])
    seeds=' / '.join(str(s) for s in sorted({int(v['seed']) for v in r if v['model'] in SURVEY_FAMILIES}))
    table('survey',f'Survey results, with seeds {seeds} shown separately. Packet errors average weak- and strong-prior normalized errors with equal weight.', ['Model','Train length','64k MSE','Arrival error','8k-later error'],body,'llrrr')
    r=read('gradient.csv');body=[]
    for c,label in [('reset','Reset every 512'),('detach','Carry, detach every 512'),('full','Full 16k gradients')]:
        vals=[float(pick(r,condition=c,seed=s,history=65536)[0]['mse']) for s in [185,186,188]]
        body.append([label,*[f'{v:.3g}' for v in vals],f'{np.mean(vals):.3g}'])
    table('gradient','Gradient-horizon control on 2,048 canonical series. These full-parameter continuations are separate from the restricted-adaptation study.', ['Condition','Seed 185','Seed 186','Seed 188','Mean'],body,'lrrrr')
    s=json.loads((D/'decay_full_scale/summary.json').read_text());body=[]
    for c,label in [('base','Retrained base'),('coupled_train','Coupled'),('rls','Write decay, no fading'),('learned2','Learned exponent'),('alpha1_only','No fading'),('split','Write decay only')]:
        r=s['B_ratio_to_retrained_base'][c]['65536']
        body.append([label,*[f"{r['per_seed'][str(seed)]:.3f}" for seed in [185,186,188]],f"{r['mean_mse']:.3g}"])
    table('schedules','Training-time schedule controls at 64k. Ratios use each seed\'s retrained baseline; the last column is the mean absolute error.', ['Schedule','Ratio 185','Ratio 186','Ratio 188','Mean MSE'],body,'lrrrr')
    r=read('gate.csv');body=[]
    for seed in [185,186]:
        for c,label in [('native','Original'),('A','A: read / levels'),('B','B: read / changes'),('C','C: evidence / levels'),('D','D: evidence / changes')]:
            att=100*(1-float(pick(r,seed=seed,model=c,metric='attenuation_ratio',position=0)[0]['estimate']))
            er=[float(pick(r,seed=seed,model=c,metric='relative_response_mse',prior='both',position=p)[0]['estimate']) for p in [0,8192]]
            mse=float(pick(r,seed=seed,model=c,metric='oracle_mse',position=65536)[0]['estimate'])
            body.append([seed,label,f'{att:.1f}',f'{er[0]:.2f}',f'{er[1]:.3f}',f'{mse:.3g}'])
    table('gates','Complete gate factorial. Response reduction is a percentage at arrival; response errors average the separately normalized weak- and strong-prior errors with equal weight. All rows use the gate study\'s paired evaluation.', ['Seed','Condition','Reduction','Arrival error','Late error','64k MSE'],body,'llrrrr')

if __name__=='__main__':main()
