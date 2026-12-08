"""Collect decay-ablation results into metrics.csv, summary.json and figures (CPU only).

Pairing:
  * test-time conditions on Alex's base checkpoints are paired with that seed's
    shared-gate-path `baseline` (same model, cohort, queries);
  * trained arms are paired with the same-seed retrained `base` (same hardware and
    data stream), and also reported against Alex's baseline.
Ratios are per seed; means are the mean of per-seed ratios.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path('/clusterfs/bebb/users/pghosh2/182_project/project182')
OUT = ROOT / 'results/2026-12-07-decay-ablations-full-scale'
PRIOR = ROOT / 'results/2026-12-02-gdn-beta-schedules/summary.json'
SEEDS = [185, 186, 188]
GRID = ['baseline', 'beta_only', 'alpha_slow_only', 'coupled_eq', 'alpha1_only', 'beta_alpha1']
ARMS = ['base', 'split', 'alpha1_only', 'rls', 'coupled_train', 'learned2']


def load(path):
    p = OUT / path
    return json.loads(p.read_text()) if p.exists() else None


def collect():
    rows = []
    for s in SEEDS:
        r = load(f'canonical/base_s{s}/result.json')
        for x in (r or {}).get('rows', []):
            rows.append(dict(section='A', cohort='ar1_comparison_v1', model='base_alex', seed=s,
                             condition=x['condition'], history=x['history'], mse=x['mse'], series_se=x['series_se'],
                             t0=x.get('t0'), p=x.get('p')))
        for arm in ARMS:
            m = load(f'train/{arm}_s{s}/manifest.json')
            if m and m.get('status') == 'finished':
                for x in m['canonical']:
                    rows.append(dict(section='B', cohort='ar1_comparison_v1', model=f'trained_{arm}', seed=s,
                                     condition='trained_schedule', history=x['history'], mse=x['mse'],
                                     series_se=x['series_se'], t0=None, p=None))
        for section, path, cohort in [('stack', f'stack/s{s}/result.json', 'ar1_comparison_v1'),
                                      ('confirm', f'confirmation/s{s}/result.json', 'confirm_93093003')]:
            r = load(path)
            for x in (r or {}).get('rows', []):
                rows.append(dict(section=section, cohort=cohort, model=x['model'], seed=x['seed'],
                                 condition=x['condition'], history=x['history'], mse=x['mse'],
                                 series_se=x['series_se'], t0=x.get('t0'), p=x.get('p')))
    return rows


def table(rows, cohort):
    t = {}
    for r in rows:
        if r['cohort'] == cohort:
            t[(r['model'], r['condition'], r['seed'], r['history'])] = r['mse']
    return t


def ratios(t, key, ref, histories):
    """Per-seed ratio of (model, condition) to reference (model, condition) at each history."""
    out = {}
    for h in histories:
        per = {s: t[(*key, s, h)] / t[(*ref, s, h)] for s in SEEDS if (*key, s, h) in t and (*ref, s, h) in t}
        if per:
            out[h] = dict(per_seed=per, mean_ratio=float(np.mean(list(per.values()))),
                          mean_mse=float(np.mean([t[(*key, s, h)] for s in per])))
    return out


def figures(t, histories, prior):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [
        ('A_test_time_grid', [('base_alex', c) for c in GRID], 'Test-time grid on frozen base (all heads)'),
        ('B_train_time_arms', [(f'trained_{a}', 'trained_schedule') for a in ARMS], 'Train-time arms (own schedule)'),
        ('C_comparison', [('base_alex', 'baseline'), ('base_alex', 'coupled_eq'),
                          ('trained_rls', 'trained_schedule'), ('trained_coupled_train', 'trained_schedule')],
         'Base vs test-time fix vs trained-in fix'),
    ]
    hs = np.array(histories)
    for name, series, title in panels:
        # mean over seeds
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for model, condition in series:
            ys = [np.mean([t[(model, condition, s, h)] for s in SEEDS if (model, condition, s, h) in t] or [np.nan])
                  for h in histories]
            if not np.all(np.isnan(ys)):
                ax.plot(hs, ys, marker='o', ms=3, label=f'{model} / {condition}')
        if name == 'C_comparison':
            ax.plot(hs, prior['bayes_mse'], 'k--', lw=1, label='Bayes')
            ax.plot(hs, prior['transformer_mean_mse'], 'k:', lw=1, label='Transformer (seeds 185/186/187)')
        ax.set(xscale='log', yscale='log', xlabel='history', ylabel='MSE vs oracle (mean of 3 seeds)', title=title)
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(OUT / f'{name}_mean.{ext}', dpi=150)
        plt.close(fig)
        # per seed
        fig, axes = plt.subplots(1, len(SEEDS), figsize=(14, 4), sharey=True)
        for ax, s in zip(axes, SEEDS):
            for model, condition in series:
                ys = [t.get((model, condition, s, h), np.nan) for h in histories]
                if not np.all(np.isnan(ys)):
                    ax.plot(hs, ys, marker='o', ms=3, label=f'{model} / {condition}')
            ax.set(xscale='log', yscale='log', xlabel='history', title=f'seed {s}')
        axes[0].set_ylabel('MSE vs oracle'); axes[-1].legend(fontsize=6)
        fig.suptitle(title); fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(OUT / f'{name}_by_seed.{ext}', dpi=150)
        plt.close(fig)


def main():
    rows = collect()
    with open(OUT / 'metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    prior = json.loads(PRIOR.read_text())
    histories = prior['histories']
    t = table(rows, 'ar1_comparison_v1')
    S = dict(histories=histories, bayes_mse=prior['bayes_mse'], transformer_mean_mse=prior['transformer_mean_mse'],
             transformer_note='Transformer seeds 185/186/187 (canonical, from results/2026-11-30-fixed-cohort-comparison)',
             locked_test_time=load('locked_test_time.json'))
    ref_a = ('base_alex', 'baseline')
    S['A_ratio_to_alex_baseline'] = {c: ratios(t, ('base_alex', c), ref_a, histories)
                                     for c in GRID + ['baseline_inkernel', 'beta_only_selected', 'coupled_eq_selected']}
    S['B_ratio_to_retrained_base'] = {a: ratios(t, (f'trained_{a}', 'trained_schedule'),
                                                ('trained_base', 'trained_schedule'), histories) for a in ARMS}
    S['B_ratio_to_alex_baseline'] = {a: ratios(t, (f'trained_{a}', 'trained_schedule'), ref_a, histories) for a in ARMS}
    S['stack_ratio_to_alex_baseline'] = {m: ratios(t, (m, 'trained+coupled_eq'), ref_a, histories)
                                         for m in ['trained_rls', 'trained_coupled_train']}
    tc = table(rows, 'confirm_93093003')
    if tc:
        hc = sorted({k[3] for k in tc})
        S['confirmation_ratio_to_alex_baseline'] = {
            f'{m}/{c}': ratios(tc, (m, c), ref_a, hc)
            for m, c in {(k[0], k[1]) for k in tc}}
    # training checks
    checks = {}
    for arm in ARMS:
        for s in SEEDS:
            m = load(f'train/{arm}_s{s}/manifest.json')
            if m:
                checks[f'{arm}_s{s}'] = {k: m.get(k) for k in [
                    'status', 'training_data_matches_base', 'init_parameter_sha256', 'step0_loss_unscheduled',
                    'step0_loss_scheduled', 'training_elapsed_seconds', 'final_p', 'checkpoint_sha256']}
    S['training_checks'] = checks
    inits = {}
    for k, v in checks.items():
        inits.setdefault(k.split('_s')[-1], set()).add(v['init_parameter_sha256'])
    S['same_init_within_seed'] = {s: len(v) == 1 for s, v in inits.items()}
    for name in ['audit', 'shift']:
        S[name] = {s: load(f'diagnostics/{name}_s{s}/{name}.json') is not None for s in SEEDS}
    (OUT / 'summary.json').write_text(json.dumps(S, indent=2, default=str) + '\n')
    figures(t, histories, prior)
    print('rows', len(rows))


if __name__ == '__main__':
    main()
