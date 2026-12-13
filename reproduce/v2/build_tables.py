"""Generate appendix tables directly from bundled numerical records."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'; T=ROOT/'tables'

def read(name):return list(csv.DictReader((D/name).open()))
def pick(rows,**kw):return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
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

def main():
    T.mkdir(exist_ok=True)
    endpoints = pick(read('adaptation_context.csv'), history=65536)
    means = {name: np.mean([float(r['oracle_mse']) for r in pick(endpoints, condition=name)])
             for name in {r['condition'] for r in endpoints}}
    (T/'adaptation_context.tex').write_text(adaptation_context_table(means))
    r=read('survey.csv');body=[]
    for model,label in [('delta_net','DeltaNet'),('gated_deltanet','GDN'),('kda','KDA'),('gated_deltanet2','GDN-2'),('iso_kdn','Iso-KDN')]:
        for length in [512,4096]:
            vals=[]
            for metric,pos in [('oracle_mse',65536),('relative_response_mse',0),('relative_response_mse',8192)]:
                v=pick(r,model=model,train_length=length,metric=metric,position=pos)
                vals.append(' / '.join(f"{float(x['estimate']):.3g}" for x in sorted(v,key=lambda x:x['seed'])))
            body.append([label,f'{length:,}',*vals])
    table('survey','Survey results, with seeds 185 / 186 shown separately. Packet errors average weak- and strong-prior normalized errors with equal weight.', ['Model','Train length','64k MSE','Arrival error','8k-later error'],body,'llrrr')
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
