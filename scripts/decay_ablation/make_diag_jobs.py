"""Build post-batch job JSONs at job start. Usage: make_diag_jobs.py KIND SEED -> prints job path.

KIND: audit | shift | stack | confirm. Requires locked_test_time.json (dev-locked T0/p).
Confirmation set is pre-registered (written 2026-12-07, before any canonical result was read):
  Alex base: baseline, coupled_eq (dev-locked); trained arms: base, rls, coupled_train (own schedules).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_plan import BASE, COHORTS, MODES, OUT, TEST_GRID, cond  # noqa: E402

SHIFT = dict(name='shift_93094003', seed=93094003, series=256, switch=8192,
             histories=[4096, 8191, 8192 + 256, 8192 + 1024, 8192 + 4096, 8192 + 8192, 32768])
PREREGISTERED_CONFIRMATION = dict(test_time=['baseline', 'coupled_eq'], trained=['base', 'rls', 'coupled_train'])


def locked_conditions(names):
    locked = json.loads((OUT / 'locked_test_time.json').read_text())['locked']
    out = []
    for name in names:
        be, al = MODES[name]
        out.append(cond(name, be, al) if name == 'baseline' else
                   cond(name, be, al, locked[name]['t0'], locked[name]['p']))
    return out


def alex(seed, conds):
    b = next(x for x in BASE if x['seed'] == seed)
    return dict(label='base_alex', seed=seed, checkpoint=b['path'], sha256=b['sha256'], conditions=conds)


def trained(arm, seed, conds):
    m = OUT / 'train' / f'{arm}_s{seed}' / 'manifest.json'
    if not m.exists():
        return None
    man = json.loads(m.read_text())
    if man.get('status') != 'finished':
        return None
    return dict(label=f'trained_{arm}', seed=seed, checkpoint=man['checkpoint'], sha256=man['checkpoint_sha256'],
                conditions=conds)


def own():
    return [dict(label='trained_schedule', beta='const', alpha='const', heads='none')]


def build(kind, seed):
    if kind == 'audit':
        models = [alex(seed, locked_conditions(TEST_GRID))]
        models += [m for arm in ['base', 'rls', 'coupled_train', 'alpha1_only', 'split'] if (m := trained(arm, seed, own()))]
        return dict(kind='audit', models=models, positions=[512, 2048, 8192, 32768], chunk_length=4096,
                    cohort=dict(seed=COHORTS['head_selection']['seed'], series=COHORTS['head_selection']['series']),
                    output=str(OUT / 'diagnostics' / f'audit_s{seed}'))
    if kind == 'shift':
        models = [alex(seed, locked_conditions(['baseline', 'coupled_eq']))]
        models += [m for arm in ['base', 'rls', 'coupled_train'] if (m := trained(arm, seed, own()))]
        return dict(kind='shift', models=models, cohort=SHIFT, batch_size=32, chunk_length=4096,
                    output=str(OUT / 'diagnostics' / f'shift_s{seed}'))
    if kind == 'stack':
        ce = locked_conditions(['coupled_eq'])[0]
        stacked = dict(ce, label='trained+coupled_eq', stack_on_trained=True)
        models = [m for arm in ['rls', 'coupled_train'] if (m := trained(arm, seed, [stacked]))]
        return dict(kind='eval', models=models, cohort=COHORTS['canonical'], batch_size=32, chunk_length=4096,
                    output=str(OUT / 'stack' / f's{seed}'))
    if kind == 'confirm':
        models = [alex(seed, locked_conditions(PREREGISTERED_CONFIRMATION['test_time']))]
        models += [m for arm in PREREGISTERED_CONFIRMATION['trained'] if (m := trained(arm, seed, own()))]
        return dict(kind='eval', models=models, cohort=COHORTS['confirmation'], batch_size=32, chunk_length=4096,
                    preregistered=PREREGISTERED_CONFIRMATION, output=str(OUT / 'confirmation' / f's{seed}'))
    raise ValueError(kind)


def main():
    kind, seed = sys.argv[1], int(sys.argv[2])
    job = build(kind, seed)
    path = OUT / 'jobs' / f'{kind}_s{seed}.json'
    path.write_text(json.dumps(job, indent=2) + '\n')
    print(path)


if __name__ == '__main__':
    main()
