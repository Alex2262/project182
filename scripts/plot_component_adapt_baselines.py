"""Overlay saved baselines, explicitly retaining their different evaluation cohort."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/2026-11-26-gdn-component-adaptation'
HS = np.array([512, 1024, 2048, 4096, 8192, 16384, 32768, 65536])
SEEDS = [185, 186, 188, 189, 190]
ARMS = ['query', 'memory_output', 'final_mlp', 'update_gates', 'full']
LABELS = ['Query only', 'Memory-output processing', 'Final MLP only', 'Memory-update gates', 'Full fine-tuning']
COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00']

def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def main():
    rows = read_csv(OUT / 'metrics.csv')
    def adapted(arm, step):
        lookup = {(int(r['seed']), int(r['history'])): float(r['oracle_mse'])
                  for r in rows if r['arm'] == arm and r['cohort'] == 'test' and int(r['step']) == step}
        return np.array([[lookup[s, int(h)] for h in HS] for s in SEEDS])
    sources = {
        'transformer': 'results/2026-11-25-fixed512-baseline-three-seeds/metrics.csv',
        'gdn4k': 'results/2026-11-26-gdn-context-five-seeds/metrics.csv',
    }
    tf = [r for r in read_csv(ROOT / sources['transformer'])
          if r['family'] == 'transformer_nope' and r['policy'] == 'full']
    gd = [r for r in read_csv(ROOT / sources['gdn4k'])
          if int(r['train_context']) == 4096 and r['policy'] == 'full']
    def matrix(records, seeds, histories):
        lookup = {(int(r['seed']), int(r['history'])): float(r['mse']) for r in records}
        assert len(lookup) == len(records) == len(seeds) * len(histories)
        return np.array([[lookup[s, int(h)] for h in histories] for s in seeds])
    tf_hs = np.array(sorted({int(r['history']) for r in tf}))
    assert tf_hs.tolist() == HS[:6].tolist()
    tf_values = matrix(tf, [185, 186, 187], tf_hs)
    gd_values = matrix(gd, SEEDS, HS)
    summary = json.loads((OUT / 'summary.json').read_text())
    bayes = [next(r['bayes_mse'] for r in summary['aggregate'] if r['history'] == h) for h in HS]
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(12.8, 8.1))
    plotted = []
    def curve(x, y, label, color, style='-', marker='o', shade=True, lw=2):
        ax.plot(x, y.mean(0), color=color, ls=style, marker=marker, ms=4, lw=lw, label=label)
        if shade:
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.07)
        plotted.append(dict(label=label, histories=x.tolist(), mean=y.mean(0).tolist(), seed_values=y.tolist()))
    curve(HS, adapted('query', 0), 'Original GDN · train 512', '#222222', '--', None, False)
    for arm, label, color in zip(ARMS, LABELS, COLORS):
        curve(HS, adapted(arm, 250), label, color)
    curve(tf_hs, tf_values, 'Transformer · train 512* (3 seeds)', '#6A3D9A', '-.', 's', lw=2.6)
    curve(HS, gd_values, 'GDN · train 4k* (5 seeds)', '#795548', '-.', 'D', lw=2.6)
    ax.plot(HS, bayes, ':', color='#777777', lw=2, label='Bayes · adaptation test cohort')
    ax.axvline(8192, color='#999999', ls=':', lw=1)
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    ax.set_xticks(HS, ['512', '1k', '2k', '4k', '8k', '16k', '32k', '64k'])
    ax.set_xlabel('Observed history at evaluation')
    ax.set_ylabel('MSE against true conditional mean')
    ax.grid(axis='y', alpha=.2)
    ax.set_title('Brief GDN adaptation compared with Transformer and 4k-trained GDN', pad=14)
    ax.legend(loc='lower left', fontsize=9.3, ncol=2)
    fig.text(.5, .075, 'Adaptation: 512-trained GDN + 250 steps on 8k histories; five seeds, 2,048 fresh test series.', ha='center', fontsize=10)
    fig.text(.5, .048, '*Saved baselines: 512 different validation series; same task distribution. Transformer evaluated only through 16k.', ha='center', fontsize=10)
    fig.text(.5, .021, 'Shading spans model seeds, not confidence intervals. Vertical line marks adaptation history. All models are 4 × 256.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .10, 1, 1))
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'adaptation_history_with_baselines.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    (OUT / 'adaptation_history_with_baselines.json').write_text(json.dumps(dict(
        curves=plotted, baseline_sources=sources,
        comparison='Descriptive overlay across different evaluation cohorts; not a paired comparison.',
        adaptation_test=dict(seed=93040003, series=2048),
        baseline_validation=dict(seed=920000000, series=512),
        base_training_positions=327680000, adaptation_added_positions=32768000,
        transformer_max_evaluated_history=16384), indent=2) + '\n')
    print(json.dumps({r['label']: {'last_history': r['histories'][-1], 'last_mse': r['mean'][-1]} for r in plotted}, indent=2))

if __name__ == '__main__':
    main()
