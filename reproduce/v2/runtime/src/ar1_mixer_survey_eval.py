"""Whole-sequence AR(1) evaluation shared by all mixer families.

Each batch starts from an empty model state. One causal forward supplies all
requested positions on the branch, including for mixers without a cache API.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ar1_prefix_twin_inputs import _array_hash
from forecast_eval_stream import transition_tokens
from gate_rescue_data import BRANCHES, GateRescueData, HISTORIES, LEVELS, PACKET_TIMES, ROOT


PROTOCOL = ROOT / 'config/evaluation/ar1_response_v1.json'


def load_cohort(cache_dir=None):
    data = GateRescueData('eval', cache_dir=cache_dir)
    protocol = json.loads(PROTOCOL.read_text())
    axes = protocol['packet']
    if (tuple(axes['levels']) != tuple(LEVELS) or tuple(axes['branches']) != tuple(BRANCHES)
            or tuple(axes['read_positions']) != tuple(PACKET_TIMES)):
        raise ValueError('Input generator axes differ from the response protocol')
    hashes = {
        'ordinary_fp32_sha256': _array_hash(data.observed),
        'alternative_block_sha256': _array_hash(data.alternative),
        'prefix_sha256': {level: _array_hash(data.prefixes[level]) for level in LEVELS},
    }
    if hashes != protocol['input_hashes']:
        raise ValueError('Canonical observation hashes differ from the response protocol')
    return data, hashes


@torch.inference_mode()
def predict_paths(model, get_paths, times, count, *, batch_size, device, deadline):
    """Score observation rows with adjacent (y[t-1],y[t]) tokens from step 1."""
    if count < 1 or batch_size < 1 or not times or tuple(sorted(set(times))) != tuple(times) or times[0] < 1:
        raise ValueError('Positive count, batch size and increasing prediction times required')
    result = np.empty((count, len(times)), dtype=np.float32)
    indices = torch.as_tensor(times, dtype=torch.long, device=device) - 1
    def forward(rows):
        source = get_paths(rows)
        if source.shape != (rows.stop - rows.start, times[-1] + 1):
            raise ValueError('Observation rows or final endpoint differ from protocol')
        values = torch.tensor(source, dtype=torch.float32, device=device)
        predictions = model(transition_tokens(values, 0, times[-1]))
        if predictions.shape != (len(source), times[-1]):
            raise ValueError('Forecaster must return one scalar prediction per transition')
        return predictions.index_select(1, indices).float().cpu().numpy()

    first = 0
    while first < count:
        if time.monotonic() > deadline:
            raise TimeoutError('Evaluation time budget exhausted')
        rows = slice(first, min(count, first + batch_size))
        try:
            result[rows] = forward(rows)
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
        else:
            first = rows.stop
            continue
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite model predictions at scored positions')
    return result


def evaluate(model, metadata, *, device='cuda', cache_dir=None, cohort=None,
             ordinary_batch_size=4, packet_batch_size=16, deadline=float('inf')):
    """Return arrays compatible with scripts/score_ar1_architecture.py."""
    if cohort is None:
        cohort = load_cohort(cache_dir)
    data, input_hashes = cohort
    model.eval()
    opts = dict(device=device, deadline=deadline)
    ordinary = predict_paths(model, data.ordinary, HISTORIES, data.n, batch_size=ordinary_batch_size, **opts)
    packets = np.empty((data.n, len(LEVELS), len(BRANCHES), len(PACKET_TIMES)), dtype=np.float32)
    for i, level in enumerate(LEVELS):
        for j, branch in enumerate(BRANCHES):
            packets[:, i, j] = predict_paths(model, lambda rows: data.packet(rows, level, branch),
                                             PACKET_TIMES, data.n, batch_size=packet_batch_size, **opts)
    return dict(series_ids=np.arange(data.n), histories=np.array(HISTORIES), levels=np.array(LEVELS),
                branches=np.array(BRANCHES), delays=np.subtract(PACKET_TIMES, PACKET_TIMES[0]),
                ordinary=ordinary, packet=packets, metadata=np.array(json.dumps(dict(metadata, input_hashes=input_hashes))))


def evaluate_checkpoint(path, expected_sha, output, *, device='cuda', **kwargs):
    """Reconstruct the training model, verify the file, and publish completed predictions atomically."""
    from forecast_reference import build_reference_forecaster
    path = Path(path)
    with path.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    if expected_sha != digest:
        raise ValueError(f'Checkpoint digest differs from its training manifest: {path}')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    config = saved['config']
    if saved['completed_steps'] != config['training']['steps']:
        raise ValueError('Survey requires final trained checkpoints')
    model = build_reference_forecaster(config['model'])
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model.to(device)
    meta = dict(model=config['model']['family'], seed=config['training']['seed'],
                train_length=config['training']['lengths'][0], checkpoint_sha256=digest,
                backend=f'{device} torch {torch.__version__} {config["model"]["precision"]} full causal forward')
    out = evaluate(model, meta, device=device, **kwargs)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.partial.npz')
    np.savez_compressed(temp, **out)
    temp.replace(output)
