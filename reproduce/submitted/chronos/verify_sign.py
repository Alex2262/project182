"""Verify sign_replay.json from the small per-series forecast arrays, without loading the model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    record = json.loads((args.directory / 'sign_replay.json').read_text())
    arrays_path = args.directory / record['arrays']
    if hashlib.sha256(arrays_path.read_bytes()).hexdigest() != record['arrays_sha256']:
        raise ValueError('Sign replay arrays do not match the digest in the result file.')
    with np.load(arrays_path, allow_pickle=False) as values:
        a = values['coefficient']
        lengths = values['lengths'].tolist()
        forecasts = {'chronos_mse': values['chronos'], 'bayes_mse': values['bayes'], 'zero_mse': np.zeros_like(values['oracle'])}
        oracle = values['oracle']
    if a.shape != (1024,) or lengths != [64, 256, 1024, 2048] or oracle.shape != (len(lengths), a.size):
        raise ValueError('Unexpected sign replay dimensions.')
    print('history   coefficient       n     Chronos MSE       Bayes MSE        zero MSE')
    for i, length in enumerate(lengths):
        for name, mask in [('positive', a > .5), ('middle', np.abs(a) < .5), ('negative', a < -.5)]:
            scores = record['scores'][str(length)][name]
            if scores['n'] != mask.sum():
                raise ValueError(f'Count mismatch for {name}')
            for label, predictions in forecasts.items():
                if predictions.shape != oracle.shape:
                    raise ValueError(f'Invalid dimensions for {label}')
                actual = ((predictions[i, mask] - oracle[i, mask]) ** 2).mean()
                np.testing.assert_allclose(actual, scores[label], atol=1e-13, rtol=1e-11)
            print(f"{length:7d}   {name:<12} {scores['n']:4d}   {scores['chronos_mse']:13.8g}   {scores['bayes_mse']:13.8g}   {scores['zero_mse']:13.8g}")


if __name__ == '__main__':
    main()
