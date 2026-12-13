"""Verify and export the 30-checkpoint architecture survey on the frozen AR(1) protocols."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from ar1_survey_transformer_context import transformer_ordinary

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'reproduce/v2'
if (RELEASE/'runtime/scripts/score_ar1_architecture.py').is_file():
    sys.path.insert(0, str(RELEASE/'runtime/scripts'))
from score_ar1_architecture import load_inputs, score, RESPONSE_PROTOCOL
from score_gate_rescue import csvwrite, read_protocol

RESULTS = ROOT / 'results'
OUT = RESULTS / '2026-12-12-ar1-mixer-seed187'
RUNS = ROOT / 'outputs/ar1_mixer_survey'
HISTORICAL = RELEASE/'data' if (RELEASE/'data/survey_plan.json').is_file() else ROOT/'report/v2/data'
THIRD = RUNS / 'alex_261212_ar1_mixer_seed187'
FAMILIES = ('delta_net', 'gated_deltanet', 'kda', 'gated_deltanet2', 'iso_kdn')
LENGTHS = (512, 4096)
N = 2048
# The first 4k worker generated the expected x86 stream independently before training.
SEED187_4096_STREAM = '57b91e2093e5ef801bd8ba162057b615559b1547cd9ac30eb1e199d0868e95c5'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(plan_path, predictions, seeds, receipt_folder=None):
    configs = load(plan_path)['configs']
    grid = {(m, length, seed) for m in FAMILIES for length in LENGTHS for seed in seeds}
    actual = [(c['model']['family'], c['training']['lengths'][0], c['training']['seed']) for c in configs]
    if set(actual) != grid or len(actual) != len(grid):
        raise ValueError(f'Plan does not contain the complete expected grid: {plan_path}')
    expected_paths = {c['run_name'] + '.npz' for c in configs}
    found_paths = {p.name for p in predictions.glob('*.npz')}
    if expected_paths != found_paths:
        raise ValueError(f'{predictions}: missing {sorted(expected_paths-found_paths)}, unexpected {sorted(found_paths-expected_paths)}')
    if receipt_folder is None:
        receipt_path = HISTORICAL / 'survey_receipts.json'
        old_receipts = {r['run_name']: r for r in load(receipt_path)}
        if set(old_receipts) != {c['run_name'] for c in configs}:
            raise ValueError('Historical receipt names disagree with the frozen plan')
    for key, c in zip(actual, configs):
        name = c['run_name']
        path = predictions / (name + '.npz')
        if receipt_folder is None:
            receipt = old_receipts[name]
        else:
            receipt_path = receipt_folder / (name + '.json')
            receipt = load(receipt_path)
        tr = c['training']
        meta, pred, _, targets = load_inputs(path)
        if (receipt['run_name'] != name or receipt['status'] != 'finished' or
            receipt['completed_steps'] != tr['steps'] or tr['steps'] != 2500 or
            receipt['training_positions'] != tr['total_training_tokens'] or tr['total_training_tokens'] != 327680000 or
                receipt['series_consumed'] != tr['series_per_run'] or not receipt['qualification']['passed'] or
            receipt['checkpoints']['2500'] != meta['checkpoint_sha256'] or
            (meta['model'], meta['train_length'], meta['seed']) != key):
            raise ValueError(f'Forecast identity or training receipt mismatch: {name}')
        expected = SEED187_4096_STREAM if key[1:] == (4096,187) else tr['expected_training_data_sha256']
        if expected and expected != receipt['training_data_sha256']:
            raise ValueError(f'Training data hash mismatch: {name}')
        if len(receipt['training_data_sha256']) != 64:
            raise ValueError(f'Invalid training data hash: {name}')
        yield key, path, receipt_path, receipt, meta, pred, targets


def interval(vals):
    low, high = np.percentile(vals[1:], [2.5, 97.5])
    return dict(estimate=float(vals[0]), lo95=float(low), hi95=float(high))


def same_artifact(new, existing):
    if digest(new) == digest(existing):
        return True
    if new.suffix != '.csv':
        return False
    # Summation order can differ across BLAS implementations at float64 roundoff.
    with new.open() as lhs, existing.open() as rhs:
        left, right = list(csv.reader(lhs)), list(csv.reader(rhs))
    if len(left) != len(right) or left[0] != right[0]:
        return False
    for a, b in zip(left[1:], right[1:]):
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if x == y:
                continue
            try:
                if np.isclose(float(x), float(y), rtol=2e-11, atol=1e-15):
                    continue
            except ValueError:
                pass
            return False
    return True


def write_results(out, include_third):
    protocol, refs = read_protocol()
    if protocol['series_count'] != N:
        raise ValueError('Unexpected canonical series count')
    seeds = (185, 186, 187) if include_third else (185, 186)
    archives = [(HISTORICAL/'survey_plan.json', HISTORICAL/'survey_predictions', (185, 186), None)]
    if include_third:
        if (OUT/'receipts/plan.json').exists():
            new_receipts, new_predictions = OUT/'receipts', OUT/'predictions'
        else:
            new_receipts, new_predictions = THIRD, THIRD/'validation'
        archives.append((new_receipts/'plan.json', new_predictions, (187,), new_receipts))
    survey_rows, summary, records = [], [], []
    stream = {}
    checkpoint_forecasts = {}
    rng = np.random.default_rng(93120741)
    weights = np.vstack([np.ones((1, N)), rng.multinomial(N, np.full(N, 1 / N), size=2000)]) / N
    if include_third:
        (out/'predictions').mkdir()
        (out/'receipts').mkdir()
        shutil.copyfile(new_receipts/'plan.json', out/'receipts/plan.json')
    for archive in archives:
        for key, path, receipt_path, receipt, meta, pred, targets in inputs(*archive):
            model, length, seed = key
            data_hash = receipt['training_data_sha256']
            if stream.setdefault((length, seed), data_hash) != data_hash:
                raise ValueError(f'Training streams differ across architectures: {key}')
            if seed == 187:
                shutil.copyfile(path, out/'predictions'/path.name)
                shutil.copyfile(receipt_path, out/'receipts'/receipt_path.name)
                if digest(out/'predictions'/path.name) != digest(path):
                    raise ValueError(f'Copy changed forecast bytes: {path}')
            scored = [r for r in score(path) if r['model']==model]
            survey_rows.extend(scored)
            endpoint = next(r['estimate'] for r in scored if r['metric']=='oracle_mse' and r['position']==65536)
            errors = {r['position']:r['estimate'] for r in scored if r['metric']=='relative_response_mse' and r['prior']=='both'}
            ratio = next(r['estimate'] for r in scored if r['metric']=='attenuation_ratio' and r['position']==0)
            summary.append(dict(model=model,train_length=length,seed=seed,n_series=N,
                                mse_64k=endpoint,arrival_response_error=errors[0],late_response_error=errors[8192],
                                arrival_strong_weak_ratio=ratio))
            checkpoint_forecasts[key] = pred
            records.append(dict(model=model,train_length=length,seed=seed,checkpoint_sha256=meta['checkpoint_sha256'],
                                backend=meta['backend'],training_data_sha256=data_hash,
                                training_seconds=receipt['training_elapsed_seconds'],
                                run_name=receipt['run_name'],
                                receipt=str(((OUT/'receipts'/receipt_path.name) if seed==187 else RELEASE/'data'/receipt_path.name).relative_to(ROOT)),
                                receipt_sha256=digest(receipt_path),
                                predictions=str(((OUT/'predictions'/path.name) if seed==187 else RELEASE/'data/survey_predictions'/path.name).relative_to(ROOT)),
                                predictions_sha256=digest(path)))
    if len({r['checkpoint_sha256'] for r in records}) != len(records):
        raise ValueError('Two survey runs report the same final checkpoint')
    old_rows = {}
    with (HISTORICAL/'survey.csv').open() as fp:
        for r in csv.DictReader(fp):
            if r['model'] in FAMILIES:
                k = (r['model'], int(r['train_length']), int(r['seed']), r['metric'], int(r['position']))
                old_rows[k] = float(r['estimate']) if r['estimate'] else np.nan
    reconstructed = {}
    for r in survey_rows:
        if r['seed'] == 187:
            continue
        metric = r['metric']
        if metric=='gain' and r['prior']=='strong':
            metric='strong_prior_gain'
        elif not (metric=='oracle_mse' or (metric=='attenuation_ratio' and r['position']==0)
                  or (metric=='relative_response_mse' and r['prior']=='both')):
            continue
        reconstructed[r['model'],r['train_length'],r['seed'],metric,r['position']]=r['estimate']
    if old_rows.keys() != reconstructed.keys():
        raise ValueError('Reconstructed rows differ from the original survey')
    for k, old_value in old_rows.items():
        value = reconstructed[k]
        np.testing.assert_allclose(value if value is not None else np.nan, old_value, rtol=2e-12, atol=1e-16,
                                   equal_nan=True, err_msg=str(k))

    bayes = targets[:, :, 1] - targets[:, :, 0]
    energy = (weights @ (bayes**2).reshape(N,-1)).reshape(-1,2,2)
    comparisons = []
    def compare(model, seed, result, metric, label, length):
        comparisons.append(dict(model=model,seed=seed,train_length=length,comparison=label,metric=metric,
                                n_series=N,**interval(result)))

    def ordinary_loss(forecast):
        return weights @ (forecast[:, -1] - refs['oracle'][:, -1])**2

    def packet_loss(forecast):
        delta = forecast[:, :, 1] - forecast[:, :, 0]
        err = weights @ ((delta - bayes)**2).reshape(N,-1)
        return (err.reshape(-1,2,2) / energy).mean(axis=1)

    bayes_loss = ordinary_loss(refs['bayes'])
    transformers, transformer_sources = transformer_ordinary(seeds)
    baseline = []
    for (length, seed), forecast in sorted(transformers.items()):
        for j, history in enumerate(refs['histories']):
            baseline.append(dict(model='transformer',train_length=length,seed=seed,history=int(history),
                                 n_series=N, mse=float(np.mean((forecast[:,j]-refs['oracle'][:,j])**2))))
    for j, history in enumerate(refs['histories']):
        baseline.append(dict(model='bayes',train_length='',seed='',history=int(history),n_series=N,
                             mse=float(np.mean((refs['bayes'][:,j]-refs['oracle'][:,j])**2))))
    for model in FAMILIES:
        for seed in seeds:
            predictions = [checkpoint_forecasts[model,length,seed] for length in LENGTHS]
            short, long = [ordinary_loss(p['ordinary']) for p in predictions]
            compare(model,seed,long-short,'mse_64k','4096 minus 512','')
            compare(model,seed,short/long,'mse_64k','512 divided by 4096','')
            short_packet, long_packet = [packet_loss(p['packet']) for p in predictions]
            for j, lag in enumerate((0,8192)):
                compare(model,seed,long_packet[:,j]-short_packet[:,j],f'response_error_delay_{lag}',
                        '4096 minus 512','')
            for length, model_loss in zip(LENGTHS,(short,long)):
                compare(model,seed,model_loss / bayes_loss,'mse_64k','model divided by Bayes',length)
                if (length,seed) in transformers:
                    tf_loss=ordinary_loss(transformers[length,seed])
                    compare(model,seed,model_loss - tf_loss,'mse_64k','model minus matched Transformer',length)
    summary.sort(key=lambda r:(FAMILIES.index(r['model']),r['train_length'],r['seed']))
    csvwrite(out/'checkpoint_summary.csv',summary)
    csvwrite(out/'scores.csv',survey_rows)
    csvwrite(out/'paired_comparisons.csv',comparisons)
    csvwrite(out/'ordinary_baselines.csv',baseline)
    (out/'verification.json').write_text(json.dumps(dict(ordinary_protocol='ar1_comparison_v1',response_protocol='ar1_response_v1',
          historical_paths='Published reproduce/v2/data; local paper-source equivalent is report/v2/data.',
          reference_hashes=protocol['reference_array_sha256'],input_hashes=load(RESPONSE_PROTOCOL)['input_hashes'],
          packet_reference_sha256=load(RESPONSE_PROTOCOL)['packet_references_sha256'],
          series=N,training_seeds=list(seeds),verified_historical_plot_rows=len(old_rows),
          training_hours=sum(r['training_seconds'] for r in records)/3600,checkpoints=records,
          transformer_ordinary_sources=[dict(train_length=k[0],seed=k[1],**v)
                                        for k,v in transformer_sources.items()]),indent=2)+'\n')
    text = ['# AR(1) mixer survey', '',
            f'{len(summary)} recurrent checkpoints, each evaluated on the same 2,048 validation series. '
            'Each checkpoint trained for 2,500 updates and 327.68M transitions. '
            'Within each seed and training length all five architectures consumed the same training data in the same order.',
            '', 'MSE at 64k is the mean squared difference from the true conditional mean over 2,048 series. '
            f'The Bayesian forecast scored {bayes_loss[0]:.6g} on these histories. '
            'Packet error is the sum of squared errors in the alternative-minus-original response divided by the sum of squared Bayesian responses. '
            'Weak and strong priors each receive half the weight. Bayes scores zero and ignoring both packets scores one.',
            '', '| Architecture | Training length | Seed | MSE at 64k | Arrival packet error | Packet error 8k later |',
            '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        text.append('| {model} | {train_length:,} | {seed} | {mse_64k:.5g} | {arrival_response_error:.4g} | {late_response_error:.4g} |'.format(**r))
    text += ['', 'The [per-checkpoint scores](scores.csv) use 2,000 whole-series bootstrap draws. '
            'The [paired comparisons](paired_comparisons.csv) reuse those same draws across architectures, histories, branches, strengths and training lengths. '
            'Intervals condition on each trained model. The [ordinary comparators](ordinary_baselines.csv) include Bayes and every verified Transformer endpoint at the indicated seeds. '
            'The 4,096-trained Transformer has archived scores for 185 and 186.', '',
            '[Checkpoint summary](checkpoint_summary.csv) · [Receipts and hashes](verification.json)']
    (out/'README.md').write_text('\n'.join(text)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--historical-only',action='store_true',help='Reproduce the 20 archived checkpoints into an explicit scratch output.')
    args=parser.parse_args()
    if args.historical_only and args.out.resolve()==OUT:
        parser.error('Provide a scratch --out when checking the original 20 checkpoints')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent,prefix='.survey-export-') as scratch:
        staged=Path(scratch)/'export'
        staged.mkdir()
        write_results(staged,not args.historical_only)
        if not args.out.exists():
            staged.rename(args.out)
        else:
            files = sorted((p for p in staged.rglob('*') if p.is_file()),
                           key=lambda p: p.name=='verification.json')
            for p in files:
                target = args.out / p.relative_to(staged)
                if target.exists() and not same_artifact(p,target):
                    raise ValueError(f'Existing export differs: {p.relative_to(staged)}')
            for p in files:
                target = args.out / p.relative_to(staged)
                target.parent.mkdir(parents=True,exist_ok=True)
                try:
                    os.link(p,target)
                except FileExistsError:
                    if not same_artifact(p,target):
                        raise
    print(f'Verified export at {args.out}',flush=True)


if __name__ == '__main__':
    main()
