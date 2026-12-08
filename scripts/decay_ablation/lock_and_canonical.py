"""After the dev sweep: lock (T0, p) per condition, write canonical eval and audit jobs.

Selection uses only the dev cohort (mean over the three base seeds of MSE at the
longest dev history). Deterministic: every seed's job computes the same lock.
Usage: lock_and_canonical.py SEED  -> prints the canonical job path for SEED.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_plan import BASE, COHORTS, MODES, OUT, SELECTED_HEADS, TEST_GRID, cond  # noqa: E402


def lock():
    rows = []
    for b in BASE:
        r = json.loads((OUT / 'dev' / f"base_s{b['seed']}" / 'result.json').read_text())
        assert r['status'] == 'finished'
        rows += r['rows']
    longest = max(r['history'] for r in rows)
    mean = {}
    for r in rows:
        if r['history'] == longest:
            mean.setdefault(r['condition'], []).append(r['mse'])
    assert all(len(v) == len(BASE) for v in mean.values())
    mean = {k: sum(v) / len(v) for k, v in mean.items()}
    locked = {}
    for name in TEST_GRID[1:]:
        cands = {k: v for k, v in mean.items() if k.startswith(name + '_T')}
        best = min(cands, key=cands.get)
        t0 = int(best.split('_T')[1].split('_p')[0]); p = float(best.split('_p')[1])
        locked[name] = dict(t0=t0, p=p, dev_mean_mse=cands[best], candidates=cands)
    out = dict(history=longest, baseline_dev_mean_mse=mean['baseline'], locked=locked,
               rule='per condition, lowest mean dev MSE over seeds at the longest dev history')
    (OUT / 'locked_test_time.json').write_text(json.dumps(out, indent=2) + '\n')
    return locked


def canonical_job(seed, locked):
    b = next(x for x in BASE if x['seed'] == seed)
    conds = [dict(cond('baseline_inkernel', 'const', 'const'), in_kernel=True), cond('baseline', 'const', 'const')]
    for name in TEST_GRID[1:]:
        be, al = MODES[name]
        conds.append(cond(name, be, al, locked[name]['t0'], locked[name]['p']))
    if any(SELECTED_HEADS[seed]):
        # Secondary: Alex/Avy selected slow heads only. beta_only at Alex's best turn-on (512, p=1),
        # coupled_eq at the all-heads locked values.
        for name, t0, p in [('beta_only', 512, 1.0), ('coupled_eq', locked['coupled_eq']['t0'], locked['coupled_eq']['p'])]:
            be, al = MODES[name]
            c = cond(f'{name}_selected', be, al, t0, p); c['heads'] = SELECTED_HEADS[seed]
            conds.append(c)
    return dict(kind='eval', model_label='base_alex', seed=seed, checkpoint=b['path'], checkpoint_sha256=b['sha256'],
                cohort=COHORTS['canonical'], conditions=conds, batch_size=32, chunk_length=4096,
                output=str(OUT / 'canonical' / f'base_s{seed}'))


def audit_job(seed, locked):
    b = next(x for x in BASE if x['seed'] == seed)
    conds = [cond('baseline', 'const', 'const')]
    for name in TEST_GRID[1:]:
        be, al = MODES[name]
        conds.append(cond(name, be, al, locked[name]['t0'], locked[name]['p']))
    return dict(kind='audit', seed=seed, checkpoint=b['path'], checkpoint_sha256=b['sha256'],
                cohort=dict(seed=COHORTS['head_selection']['seed'], series=COHORTS['head_selection']['series']),
                positions=[512, 2048, 8192, 32768], chunk_length=4096, conditions=conds,
                output=str(OUT / 'audit' / f'base_s{seed}'))


def main():
    seed = int(sys.argv[1])
    locked = lock()
    jobs = OUT / 'jobs'
    for kind, fn in [('canonical', canonical_job), ('audit', audit_job)]:
        path = jobs / f'{kind}_s{seed}.json'
        path.write_text(json.dumps(fn(seed, locked), indent=2) + '\n')
    print(jobs / f'canonical_s{seed}.json')


if __name__ == '__main__':
    main()
