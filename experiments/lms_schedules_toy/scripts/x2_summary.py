import json, glob, numpy as np
arms = ['base', 'nodec', 'sched', 'fixed']
names = {'base': 'forget + constant (normal)', 'nodec': 'no forget + constant', 'sched': 'forget + 1/t', 'fixed': 'no forget + 1/t'}
R = {}
for f in glob.glob('toyruns/x2/eval_*.json'):
    _, arm, s = f[:-5].split('_'); R[(arm, s)] = json.load(open(f))
seeds = sorted({s for _, s in R})
for pos in ['128', '1024', '4096']:
    print(f'--- error x1e-4 at {pos} (seeds {seeds}); bayes', round(next(iter(R.values()))[pos]['bayes'] * 1e4, 2) if R else '')
    for a in arms:
        v = [R[(a, s)][pos]['model'] * 1e4 for s in seeds if (a, s) in R]
        rel = [R[(a, s)][pos]['model'] / R[('base', s)][pos]['model'] for s in seeds if (a, s) in R and ('base', s) in R]
        print(f'{names[a]:28s}', [round(x, 2) for x in v], ' ratio to baseline:', [round(x, 2) for x in rel])
