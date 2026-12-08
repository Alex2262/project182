"""Smoke and unit tests for Hypothesis H1 coupled equilibrium annealing."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "exp_h1_coupled_eq"))

from forecast_data import sample_streams
from forecast_models_h1 import Forecaster
from h1_coupled_eq import (
    ARMS,
    CoupledEqLegacyHook,
    NormLogger,
    predict_batch_legacy,
    rescale_alpha_raw_logits,
    rescale_beta_logits,
)


def test_default_off_hooks_and_neutral_equivalence():
    torch.manual_seed(0)
    cfg = {
        "family": "gated_deltanet",
        "width": 64,
        "layers": 2,
        "heads": 4,
        "key_dim": 16,
        "chunk_size": 32,
    }
    model = Forecaster(cfg).eval()
    data = sample_streams(93091003, 4, 256)
    values = torch.from_numpy(data["values"].astype(np.float32))
    histories = [64, 128, 256]

    plain = predict_batch_legacy(model, values, histories, chunk=64)
    neutral_hook = CoupledEqLegacyHook(2, 4, [[0, 1, 2, 3]] * 2, "baseline", 64, 1.0)
    neutral = predict_batch_legacy(model, values, histories, chunk=64, gate_hook=neutral_hook)
    assert torch.equal(plain, neutral)


def test_gate_logit_rescaling_math():
    torch.manual_seed(1)
    raw_b = torch.randn(2, 16, 4)
    raw_a = torch.randn(2, 16, 4)
    A_log = torch.randn(4)
    dt_bias = torch.randn(4)
    scale = torch.full((1, 16, 1), 0.25)

    # Beta rescaling: sigmoid(rescaled) == scale * sigmoid(raw)
    rescaled_b = rescale_beta_logits(raw_b, scale)
    torch.testing.assert_close(rescaled_b.sigmoid(), scale * raw_b.sigmoid(), rtol=1e-5, atol=1e-6)

    # Alpha rescaling: -exp(A_log) * softplus(rescaled_a + dt_bias) == scale * log_alpha
    log_alpha = -A_log.exp() * F.softplus(raw_a + dt_bias)
    rescaled_a = rescale_alpha_raw_logits(raw_a, A_log, dt_bias, scale)
    log_alpha_scaled = -A_log.exp() * F.softplus(rescaled_a + dt_bias)
    torch.testing.assert_close(log_alpha_scaled, scale * log_alpha, rtol=1e-4, atol=1e-5)

    # Zero scale (alpha_t = 1 -> log_alpha = 0)
    rescaled_zero = rescale_alpha_raw_logits(raw_a, A_log, dt_bias, torch.zeros_like(scale))
    log_alpha_zero = -A_log.exp() * F.softplus(rescaled_zero + dt_bias)
    torch.testing.assert_close(log_alpha_zero, torch.zeros_like(log_alpha_zero), atol=1e-6, rtol=0.0)


def test_four_arms_smoke_and_norm_logging():
    torch.manual_seed(2)
    cfg = {
        "family": "gated_deltanet",
        "width": 64,
        "layers": 2,
        "heads": 4,
        "key_dim": 16,
        "chunk_size": 32,
    }
    model = Forecaster(cfg).eval()
    data = sample_streams(93091003, 8, 512)
    values = torch.from_numpy(data["values"].astype(np.float32))
    histories = [64, 128, 256, 512]
    heads = [[0, 1], [2, 3]]

    for arm in ARMS:
        hook = CoupledEqLegacyHook(2, 4, heads, arm, turn_on=64, exponent=1.0)
        logger = NormLogger(histories)
        preds = predict_batch_legacy(model, values, histories, chunk=64, gate_hook=hook, norm_logger=logger)
        assert preds.shape == (8, 4)
        assert torch.isfinite(preds).all()
        for layer_idx in range(2):
            for h in histories:
                s_norm, sq_norm = logger.records[(layer_idx, h)]
                assert s_norm.shape == (8, 4)
                assert sq_norm.shape == (8, 4)
                assert torch.isfinite(s_norm).all() and torch.isfinite(sq_norm).all()
