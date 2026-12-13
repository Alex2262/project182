"""Replay the authors' sign_check.py and retain the per-series results behind its means."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from chronos_ar1_tests import Model, ar, bayes_next


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_directory', type=Path, help='Local Chronos-Bolt mini checkpoint directory')
    parser.add_argument('output_directory', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    directory = args.output_directory
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = Model(str(args.model_directory.resolve()), False)
    rng = np.random.default_rng(1)
    a = rng.uniform(-0.95, 0.95, 1024)
    path = ar(rng, a, 0.0, 2049)
    lengths = [64, 256, 1024, 2048]
    predictions, targets, references = [], [], []
    score = {}
    groups = {'positive': a > .5, 'middle': np.abs(a) < .5, 'negative': a < -.5}
    for length in lengths:
        history = path[:, :length + 1]
        oracle = a * history[:, -1]
        forecast = model.next(history)
        bayes = bayes_next(history)
        predictions.append(forecast)
        targets.append(oracle)
        references.append(bayes)
        score[str(length)] = {}
        for group, mask in groups.items():
            score[str(length)][group] = {
                'n': int(mask.sum()),
                'chronos_mse': float(np.mean((forecast[mask] - oracle[mask]) ** 2)),
                'bayes_mse': float(np.mean((bayes[mask] - oracle[mask]) ** 2)),
                'zero_mse': float(np.mean(oracle[mask] ** 2)),
            }
        print(length, score[str(length)], flush=True)
    arrays = directory / 'sign_replay_predictions.npz'
    np.savez_compressed(arrays, coefficient=a, lengths=lengths, chronos=predictions, oracle=targets, bayes=references)
    result = {
        'source': 'Independent CPU replay of sign_check.py from teammate branch 1ee9798bf923a0ab5d1e2b5392680d32fe2fd23e',
        'public_model': 'amazon/chronos-bolt-mini',
        'model_files_sha256': {f: digest(args.model_directory / f) for f in ('config.json','model.safetensors')},
        'device': 'cpu', 'dtype': 'float32', 'threads': args.threads,
        'python': platform.python_version(), 'platform': sys.platform, 'machine': platform.machine(),
        'packages': {pkg: version(pkg) for pkg in ['torch', 'numpy', 'scipy', 'chronos-forecasting', 'transformers', 'accelerate', 'huggingface-hub', 'safetensors']},
        'seed': 1, 'series': 1024, 'batch': 256,
        'arrays': arrays.name, 'arrays_sha256': digest(arrays), 'scores': score,
    }
    (directory / 'sign_replay.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
