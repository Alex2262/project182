"""Plot existing Transformer training-length checkpoints on the canonical cohort."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (185, 186)
LENGTHS = (512, 1024, 2048, 4096)
COLORS = {512: '#222222', 1024: '#2878b5', 2048: '#e1812c', 4096: '#28954e'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', required=True)
    args = parser.parse_args()
    control = ROOT / 'outputs/forecast_reference_train_control' / args.batch
    plan = json.loads((control / 'resolved_plan.json').read_text())
    protocol = json.loads((ROOT / 'config/evaluation/ar1_comparison_v1.json').read_text())
    old_root = ROOT / 'results/2026-11-30-fixed-cohort-comparison'
    old_plan = json.loads((old_root / 'resolved_plan.json').read_text())
    output = ROOT / 'results/2026-12-01-transformer-context-fixed-cohort'
    output.mkdir(exist_ok=True)
    histories = np.asarray(protocol['histories'])
    curves, sources, references, streams = {}, [], [], set()

    def add(config, path):
        manifest = json.loads((path / 'manifest.json').read_text())
        assert manifest['status'] == 'finished' and manifest['completed_series'] == 2048
        assert manifest['model_sha256_before'] == manifest['model_sha256_after']
        assert manifest['comparison_protocol_verified'] == protocol['reference_array_sha256']
        assert config['comparison_protocol'] == protocol
        train = config['training']
        assert train['steps'] == 2500 and train['total_training_tokens'] == 327680000
        streams.add(manifest['complete_stream_sha256'])
        with np.load(path / 'test_reference.npz') as z:
            ref = {k: z[k] for k in z.files}
        for key, expected in protocol['reference_array_sha256'].items():
            assert hashlib.sha256(np.ascontiguousarray(ref[key]).tobytes()).hexdigest() == expected
        with np.load(path / 'test_predictions.npz') as z:
            pred = z['prediction']
            assert int(z['completed_series']) == 2048
        assert pred.shape == ref['oracle'].shape == (2048, 8) and np.isfinite(pred).all()
        key = (config['model']['family'], train['lengths'][0], train['seed'])
        assert key not in curves
        curves[key] = np.mean((pred - ref['oracle']) ** 2, axis=0)
        np.testing.assert_allclose(curves[key], [r['oracle_mse'] for r in manifest['test']], rtol=1e-10)
        references.append(ref)
        sources.append(dict(family=key[0], train_context=key[1], seed=key[2],
                            path=str(path.relative_to(ROOT)), gpu=manifest['gpu'],
                            checkpoint_sha256=config['checkpoint_sha256'],
                            prediction_sha256=hashlib.sha256((path / 'test_predictions.npz').read_bytes()).hexdigest()))

    for config in plan['configs']:
        src = control / 'artifacts' / config['run_name']
        add(config, src)
        dest = output / 'raw' / config['run_name']
        dest.mkdir(parents=True, exist_ok=True)
        for file in src.iterdir():
            if file.is_file():
                shutil.copy2(file, dest / file.name)
        sources[-1]['path'] = str(dest.relative_to(ROOT))
    for config in old_plan['configs']:
        if config['model']['family'] == 'transformer_nope' and config['training']['seed'] in SEEDS:
            assert config['training']['lengths'] == [512]
            add(config, old_root / 'raw' / config['run_name'])
    assert set(curves) == {('transformer_nope', length, seed) for length in LENGTHS for seed in SEEDS}
    assert len(streams) == 1
    for ref in references[1:]:
        for key in protocol['reference_array_sha256']:
            np.testing.assert_array_equal(ref[key], references[0][key])
    bayes = np.mean((references[0]['bayes'] - references[0]['oracle']) ** 2, axis=0)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

    def draw(ax, seeds):
        for length in LENGTHS:
            values = np.stack([curves['transformer_nope', length, seed] for seed in seeds])
            label = 'Train 512' if length == 512 else f'Train {length // 1024}k'
            ax.plot(histories, values.mean(0), '-o', color=COLORS[length], label=label, ms=4)
            if len(seeds) > 1:
                ax.fill_between(histories, values.min(0), values.max(0), color=COLORS[length], alpha=.12)
        ax.plot(histories, bayes, '--', color='#777777', label='Bayes: full history')
        ax.set(xscale='log', yscale='log', xlabel='Observed history at evaluation', ylabel='MSE against oracle conditional mean')
        ax.set_xticks(histories, ['512','1k','2k','4k','8k','16k','32k','64k'])
        ax.grid(alpha=.2)
        ax.legend(fontsize=10)

    foot = ('Same 2,048 validation series, seed 93090003; nested prefixes; full-history inference.\n'
            '327.68M training positions and 2,500 steps per model. Equal tokens, not equal FLOPs.')
    fig, ax = plt.subplots(figsize=(11, 7))
    draw(ax, SEEDS)
    ax.set_title('Transformer training-context scaling · 4 layers × width 256\nMean of seeds 185/186; shading spans seeds', pad=13)
    fig.text(.5, .025, foot, ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'transformer_context_mean.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        draw(ax, [seed]); ax.set_title(f'Training seed {seed}')
    fig.suptitle('Transformer context-length comparison on the fixed cohort')
    fig.text(.5, .015, foot, ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .11, 1, .96))
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'transformer_context_by_seed.{ext}', dpi=180)
    plt.close(fig)
    rows = [dict(train_context=length, seed=seed, history=int(h), mse=float(curves['transformer_nope',length,seed][i]))
            for length in LENGTHS for seed in SEEDS for i,h in enumerate(histories)]
    with (output / 'metrics.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    means = {str(length): np.mean([curves['transformer_nope',length,s] for s in SEEDS],axis=0).tolist() for length in LENGTHS}
    summary=dict(histories=histories.tolist(),seeds=list(SEEDS),mean_mse=means,bayes_mse=bayes.tolist(),sources=sources,
                 complete_stream_sha256=next(iter(streams)),reference_array_hashes_verified=True,
                 limitations=['Equal training positions and steps, not equal training FLOPs.',
                              'Longer contexts use fewer independently sampled training series.',
                              'Two training seeds; seed ranges are not confidence intervals.',
                              'Repeatedly inspected validation cohort, not final confirmation.',
                              'Reused 512 evaluations ran on H100; new evaluations on A100 with the same BF16 policy.'])
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shutil.copy2(control/'resolved_plan.json',output/'resolved_plan.json')
    shutil.copy2(ROOT/'config/evaluation/ar1_comparison_v1.json',output/'evaluation_protocol.json')
    (output/'README.md').write_text('# Transformer training-context comparison\n\nSix existing 1k/2k/4k checkpoints (seeds 185/186) reevaluated on the canonical 2,048-series cohort, seed 93090003. The 512-trained baselines reuse the verified predictions from the previous canonical evaluation. All reference arrays match the protocol exactly and all complete-stream hashes agree. Frozen weights are unchanged. No training was performed.\n\nThe primary plot shows seed means and ranges, with a separate two-panel plot for individual seeds. Every model uses full history, at identical nested queries from 512 through 64k. All checkpoints received 327.68M training positions and 2,500 steps. This matches tokens and steps, not attention FLOPs or the number of independent series.\n\nThe old 512-series-cohort plots remain historical artifacts; they are not combined here. New evaluations use two personal A100 80GB workers, three checkpoints each, with 30-minute limits and no automatic retries. Reused 512-model evaluations were on H100 with the same BF16 policy. See summary.json for source paths and hashes.\n\nRegenerate with `python scripts/summarize_transformer_context_fixed.py --batch '+args.batch+'`.\n')
    print(json.dumps(dict(mean_mse=means,output=str(output)),indent=2))

if __name__=='__main__':
    main()
