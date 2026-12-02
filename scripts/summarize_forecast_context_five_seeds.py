"""Combine the completed fixed-context GDN grid, preserving cohort and run provenance."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [185, 186, 188, 189, 190]
CONTEXTS = [512, 1024, 2048, 4096]
COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', required=True)
    args = ap.parse_args()
    control = ROOT / 'outputs/forecast_reference_train_control' / args.batch
    plan = json.loads((control / 'resolved_plan.json').read_text())
    out = ROOT / 'results/2026-11-26-gdn-context-five-seeds'
    out.mkdir(exist_ok=True)
    table, sources, verification = {}, [], []
    for name, contexts in [('2026-11-26-gdn-endpoint-five-seeds', [512, 4096]), ('2026-11-25-ar-context-sweep', [1024, 2048])]:
        base = ROOT / 'results' / name
        for row in csv.DictReader((base / 'metrics.csv').open()):
            if row['family'] != 'gated_deltanet' or int(row['train_context']) not in contexts:
                continue
            key = (int(row['train_context']), int(row['seed']), int(row['history']), row['policy'])
            assert key not in table
            table[key] = float(row['mse'])
        sources.append(dict(path=str(base.relative_to(ROOT)), contexts=contexts))
    ref0 = None
    for c in plan['configs']:
        base = control / 'artifacts' / c['run_name']
        manifest = json.loads((base / 'manifest.json').read_text())
        tr = c['training']
        assert manifest['status'] == 'finished'
        assert manifest['completed_steps'] == tr['steps'] == 2500
        assert manifest['training_positions'] == tr['total_training_tokens'] == 327680000
        assert manifest['config'] == c
        with np.load(base / 'reference.npz') as z:
            ref = {k: z[k] for k in z.files}
        if ref0 is None:
            ref0 = ref
        else:
            for k in ['theta', 'latent_mean']:
                np.testing.assert_array_equal(ref0[k], ref[k])
            np.testing.assert_allclose(ref0['bayes_mean'], ref['bayes_mean'], rtol=0, atol=1e-12)
        with np.load(base / 'predictions_step_2500.npz') as z:
            pred, hs = z['prediction'], z['origins']
        assert np.isfinite(pred).all() and pred.shape == (512, 8, 2)
        err = ((pred - ref['latent_mean'][:, :, None]) ** 2).mean(0)
        for j, h in enumerate(hs):
            for k, policy in enumerate(['full', 'window512']):
                key = (tr['lengths'][0], tr['seed'], int(h), policy)
                assert key not in table
                table[key] = float(err[j, k])
        dst = out / 'raw' / c['run_name']
        dst.mkdir(parents=True, exist_ok=True)
        for f in base.iterdir():
            if f.is_file() and not f.name.endswith('.download'):
                shutil.copy2(f, dst / f.name)
        verification.append(dict(run=c['run_name'], training_positions=manifest['training_positions'], training_seconds=manifest['training_elapsed_seconds'], elapsed_seconds=manifest['elapsed_seconds'], completed_evaluations=list(manifest['evaluations'])))
        sources.append(dict(path=str(dst.relative_to(ROOT)), contexts=tr['lengths'], seed=tr['seed']))
    expected = {(l, s, int(h), p) for l in CONTEXTS for s in SEEDS for h in hs for p in ['full', 'window512']}
    assert set(table) == expected
    bayes = ((ref0['bayes_mean'] - ref0['latent_mean']) ** 2).mean(0)
    arrays = {l: np.array([[table[l, s, int(h), 'full'] for h in hs] for s in SEEDS]) for l in CONTEXTS}
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), sharex=True, sharey=True)
    for ax, s in zip(axes.flat, SEEDS):
        for l, color in zip(CONTEXTS, COLORS):
            ax.plot(hs, arrays[l][SEEDS.index(s)], 'o-', color=color, ms=4, lw=2, label=f'Train {l:,}')
        ax.set_title(f'Seed {s}')
    ax = axes.flat[-1]
    for l, color in zip(CONTEXTS, COLORS):
        a = arrays[l]
        ax.plot(hs, a.mean(0), 'o-', color=color, ms=4, lw=2, label=f'Train {l:,}')
        ax.fill_between(hs, a.min(0), a.max(0), color=color, alpha=.09)
    ax.set_title('Five-seed mean; shading spans seeds')
    for ax in axes.flat:
        ax.plot(hs, bayes, 'k:', lw=2, label='Bayes')
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(hs, ['512', '1k', '2k', '4k', '8k', '16k', '32k', '64k'], rotation=35)
        ax.tick_params(axis='x', labelbottom=True)
        ax.set_xlabel('Test history')
        ax.set_ylabel('Forecast MSE')
        ax.grid(axis='y', alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc='upper center', bbox_to_anchor=(.5, .945), frameon=False)
    fig.suptitle('GDN training-history sweep completed across five seeds', fontsize=19, y=.99)
    fig.text(.5, .018, 'Full-history inference. Same 512 validation series; 327.68M training positions and 2,500 steps per run. Lower is better.', ha='center', fontsize=11)
    fig.tight_layout(rect=(0, .05, 1, .89), h_pad=2)
    for ext in ['png', 'pdf']:
        fig.savefig(out / f'history_all_seeds.{ext}', dpi=180)
    plt.close(fig)
    rows = [dict(family='gated_deltanet', train_context=l, seed=s, history=h, policy=p, mse=v) for (l,s,h,p),v in sorted(table.items())]
    with (out / 'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    stats = [dict(train_context=l, full_512_mean=float(arrays[l][:,0].mean()), full_64k_mean=float(arrays[l][:,-1].mean()), full_64k_by_seed=dict(zip(map(str,SEEDS),arrays[l][:,-1].tolist()))) for l in CONTEXTS]
    summary = dict(status='finished', batch=args.batch, seeds=SEEDS, contexts=CONTEXTS, checkpoints=20, validation_seed=920000000, validation_series=512, stats=stats, sources=sources, verification=verification)
    (out / 'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shutil.copy2(control / 'resolved_plan.json', out / 'resolved_plan.json')
    (out / 'README.md').write_text('# Five-seed GDN context sweep\n\nAll 20 fixed-recipe models: training histories 512, 1024, 2048, 4096 and seeds 185, 186, 188, 189, 190. Each sees 327.68M positions in 2500 optimizer steps; sequence batches decrease with length while positions per step stay fixed.\n\nThe six new 1k/2k runs for seeds 188–190 are in raw/. Earlier results are referenced in summary.json. The history plot uses full-history predictions; metrics.csv also contains latest-512 replay. The last panel averages five seeds; shading is their range, not a confidence interval. All evaluations use the same repeatedly inspected validation cohort, seed 920000000.\n\nThese are native GDN predictions. The new six checkpoints have not yet undergone state probing; do not combine this cohort with the separate probe test cohort. No model architecture, optimizer, or probe method was changed.\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
