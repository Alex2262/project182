"""Load the historical full-history Transformer forecasts on ar1_comparison_v1."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
# Complete float64 stream fingerprint recorded by both frozen evaluations.
STREAM_SHA256 = '5aceb957f34077581c9b3a62603fde610a60c2a852517142dc7e24371cb2045f'
ARCHIVES = (
    (512, (185, 186, 187), '2026-11-30-fixed-cohort-comparison',
     'alex_261130_fixed_comparison_154156_transformer_nope_l512_s{}',
     '2026-11-25-fixed512-baseline-three-seeds'),
    (4096, (185, 186), '2026-12-01-transformer-context-fixed-cohort',
     'alex_261201_transformer_context_eval_211737_l4096_s{}',
     '2026-11-25-ar-context-sweep'),
)


def transformer_ordinary(seeds):
    """Return forecasts and source receipts keyed by (training length, seed).

    In each prediction array, rows are canonical series IDs 0 through 2047
    and columns are the protocol's eight nested history lengths.
    """
    requested = set(seeds)
    protocol_path = ROOT / 'config/evaluation/ar1_comparison_v1.json'
    if not protocol_path.is_file():
        protocol_path = ROOT / 'reproduce/v2/data/ordinary_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    expected_hashes = protocol['reference_array_sha256']
    count = protocol['series_count']
    histories = protocol['histories']
    forecasts, provenance = {}, {}
    for length, available, evaluation, pattern, training in ARCHIVES:
        archive = RESULTS / evaluation
        for seed in sorted(requested.intersection(available)):
            source = archive / 'raw' / pattern.format(seed)
            receipt = source / 'manifest.json'
            manifest = json.loads(receipt.read_text())
            config = manifest['config']
            checkpoint = Path(config['checkpoint_path'])
            train_path = RESULTS / training / 'raw' / checkpoint.parent.name / 'manifest.json'
            train = json.loads(train_path.read_text())
            if (train['status'] != 'finished' or train['run_name'] != checkpoint.parent.name
                    or train['completed_steps'] != 2500 or train['training_positions'] != 327680000
                    or checkpoint.name != 'state_step_2500.pt'
                    or train['checkpoints']['2500'] != config['checkpoint_sha256']
                    or train['config']['training'] != config['training']
                    or train['config']['model'] != config['model']
                    or config['model']['family'] != 'transformer_nope'
                    or config['training']['lengths'] != [length] or config['training']['seed'] != seed):
                raise ValueError(f'Transformer checkpoint or training receipt mismatch: {train_path}')
            if (manifest['status'] != 'finished' or manifest['run_name'] != source.name
                    or manifest['completed_series'] != count or manifest['completed_steps'] != 0
                    or manifest['model_sha256_before'] != manifest['model_sha256_after']
                    or config['comparison_protocol'] != protocol
                    or manifest['comparison_protocol_verified'] != expected_hashes
                    or manifest['complete_stream_sha256'] != STREAM_SHA256
                    or [item['history'] for item in manifest['test']] != histories):
                raise ValueError(f'Transformer evaluation or cohort mismatch: {receipt}')
            reference = source / 'test_reference.npz'
            with np.load(reference, allow_pickle=False) as data:
                hashes = {k: hashlib.sha256(np.ascontiguousarray(data[k]).tobytes()).hexdigest()
                          for k in expected_hashes}
                if hashes != expected_hashes:
                    raise ValueError(f'Transformer reference arrays differ from the protocol: {reference}')
                oracle = data['oracle']
            prediction = source / 'test_predictions.npz'
            with np.load(prediction, allow_pickle=False) as data:
                pred = data['prediction'].astype(np.float64, copy=False)
                if (data['completed_series'].item() != count or pred.shape != (count, len(histories))
                        or not np.isfinite(pred).all()):
                    raise ValueError(f'Incomplete ordinary Transformer predictions: {prediction}')
            np.testing.assert_allclose(np.mean((pred - oracle)**2, axis=0),
                                       [item['oracle_mse'] for item in manifest['test']], rtol=1e-10, atol=0)
            forecasts[length, seed] = pred
            provenance[length, seed] = {
                'predictions': str(prediction.relative_to(ROOT)),
                'prediction_sha256': hashlib.sha256(prediction.read_bytes()).hexdigest(),
                'references': str(reference.relative_to(ROOT)),
                'evaluation_receipt': str(receipt.relative_to(ROOT)),
                'training_receipt': str(train_path.relative_to(ROOT)),
                'checkpoint_sha256': config['checkpoint_sha256'],
                'complete_stream_sha256': manifest['complete_stream_sha256'],
            }
    return forecasts, provenance
