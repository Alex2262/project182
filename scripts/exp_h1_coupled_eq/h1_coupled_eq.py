"""Hypothesis H1: Coupled State-Norm Equilibrium Annealing for Gated DeltaNet.

Implements:
  gamma(t) = min(1, T_0 / t) ** p
  beta'_t  = gamma(t) * beta_t
  log(alpha'_t) = gamma(t) * log(alpha_t)   [i.e. alpha'_t = alpha_t ** gamma(t)]

Supports both:
  1. Legacy pure-PyTorch `Forecaster` (`src/forecast_models.py`) via `gate_hook` / `norm_logger`.
  2. Canonical 4x256 `ReferenceForecaster` (`src/forecast_reference.py`) via forward hooks.
"""
from contextlib import AbstractContextManager
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F


ARMS = ("baseline", "beta_only", "beta_alpha1", "coupled_eq")


def gamma_schedule(positions: torch.Tensor, turn_on: int, exponent: float) -> torch.Tensor:
    """Compute gamma(t) = min(1, T_0 / t)^p in FP32."""
    ratio = (float(turn_on) / positions.float()).clamp(max=1.0)
    if exponent == 1.0:
        return ratio
    return ratio.pow(float(exponent))


def rescale_beta_logits(raw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return FP32 logits for scale * sigmoid(raw); keep unscaled entries bit-exact."""
    r = raw.float()
    safe_scale = scale.clamp(min=1e-12)
    logp = F.logsigmoid(r) + safe_scale.log()
    changed = logp - torch.log(-torch.expm1(logp.clamp(max=-1e-7)))
    return torch.where(scale < 1.0, changed, r)


def rescale_alpha_raw_logits(
    raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Invert naive_gdn_gate so naive_gdn_gate(out, A_log, dt_bias) == scale * naive_gdn_gate(raw, ...).

    Since log_alpha = -exp(A_log) * softplus(raw + dt_bias), scaling log_alpha by `scale`
    is equivalent to scaling u = softplus(raw + dt_bias) by `scale`.
    """
    r = raw.float()
    u = F.softplus(r + dt_bias.float())
    u_scaled = u * scale.float()
    # softplus^{-1}(y) = log(expm1(y)) for small y, y + log(1 - exp(-y)) for large y.
    inv_small = torch.log(torch.expm1(u_scaled.clamp(min=1e-12, max=20.0)))
    inv_large = u_scaled + torch.log1p(-torch.exp(-u_scaled.clamp(min=20.0)))
    inv = torch.where(u_scaled > 20.0, inv_large, inv_small) - dt_bias.float()
    zero_val = torch.full_like(r, -1e4)
    out = torch.where(scale <= 0.0, zero_val, inv)
    return torch.where(scale < 1.0, out, r)


class NormLogger:
    """Records per-layer, per-head ||S_t||_F and ||S_t q_t||_2 at target checkpoints."""

    def __init__(self, checkpoints: list[int]):
        self.checkpoints = set(int(c) for c in checkpoints)
        self.offset = 0
        # (layer, pos) -> list of (norm_S, norm_Sq) tensors of shape (B, H)
        self.records: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def set_offset(self, offset: int):
        self.offset = int(offset)

    def __call__(self, layer_idx: int, local_pos: int, memory: torch.Tensor, q_last: torch.Tensor):
        global_pos = self.offset + int(local_pos)
        if global_pos not in self.checkpoints:
            return
        # memory: (B, H, K, V), q_last: (B, H, K)
        mem_f = memory.detach().float()
        s_norm = mem_f.norm(dim=(-2, -1)).cpu()
        readout = torch.einsum("bhk,bhkv->bhv", q_last.detach().float(), mem_f)
        sq_norm = readout.norm(dim=-1).cpu()
        self.records[(layer_idx, global_pos)] = (s_norm, sq_norm)


class CoupledEqLegacyHook:
    """Per-step coupled (alpha'_t, beta'_t) hook for `src/forecast_models.py:Forecaster`."""

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        heads: list[list[int]],
        arm: str,
        turn_on: int,
        exponent: float,
    ):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.heads = heads
        self.arm = arm
        self.turn_on = int(turn_on)
        self.exponent = float(exponent)
        self.positions = [0] * num_layers
        self.masks: dict[tuple[int, torch.device], torch.Tensor] = {}

    def reset(self):
        self.positions = [0] * self.num_layers

    def _mask(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, device)
        if key not in self.masks:
            mask = torch.zeros(self.num_heads, dtype=torch.bool, device=device)
            if self.heads[layer_idx]:
                mask[self.heads[layer_idx]] = True
            self.masks[key] = mask
        return self.masks[key]

    def __call__(self, layer_idx: int, log_alpha: torch.Tensor, beta: torch.Tensor):
        start = self.positions[layer_idx]
        seq_len = log_alpha.shape[1]
        self.positions[layer_idx] += seq_len
        if self.arm == "baseline" or not self.heads[layer_idx] or start + seq_len <= self.turn_on:
            return log_alpha, beta

        pos = torch.arange(start + 1, start + seq_len + 1, device=log_alpha.device, dtype=torch.float32)
        gamma = gamma_schedule(pos, self.turn_on, self.exponent)
        mask = self._mask(layer_idx, log_alpha.device)[None, None, :]
        beta_scale = torch.where(mask, gamma[None, :, None], 1.0)
        new_beta = beta * beta_scale.to(beta.dtype)

        if self.arm == "beta_only":
            new_log_alpha = log_alpha
        elif self.arm == "beta_alpha1":
            alpha_scale = torch.where(mask & (pos[None, :, None] > self.turn_on), 0.0, 1.0)
            new_log_alpha = log_alpha * alpha_scale.to(log_alpha.dtype)
        elif self.arm == "coupled_eq":
            new_log_alpha = log_alpha * beta_scale.to(log_alpha.dtype)
        else:
            raise ValueError(self.arm)
        return new_log_alpha, new_beta


class CoupledEqReferenceController(AbstractContextManager):
    """Forward-hook controller for `ReferenceForecaster` (FLA GatedDeltaNetModel)."""

    def __init__(
        self,
        model,
        heads: list[list[int]],
        arm: str,
        turn_on: int,
        exponent: float,
    ):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        self.model = model
        self.heads = heads
        self.arm = arm
        self.turn_on = int(turn_on)
        self.exponent = float(exponent)
        self.positions_b = [0] * len(model.backbone.layers)
        self.positions_a = [0] * len(model.backbone.layers)
        self.handles = []
        self.masks: dict[tuple[int, torch.device], torch.Tensor] = {}

    def reset(self):
        n = len(self.model.backbone.layers)
        self.positions_b = [0] * n
        self.positions_a = [0] * n

    def _mask(self, layer: int, num_heads: int, device: torch.device) -> torch.Tensor:
        key = (layer, device)
        if key not in self.masks:
            mask = torch.zeros(num_heads, dtype=torch.bool, device=device)
            if self.heads[layer]:
                mask[self.heads[layer]] = True
            self.masks[key] = mask
        return self.masks[key]

    def __enter__(self):
        for layer, block in enumerate(self.model.backbone.layers):
            attn = block.attn

            def b_hook(module, args, raw, layer=layer):
                start = self.positions_b[layer]
                self.positions_b[layer] += raw.shape[1]
                if self.arm == "baseline" or not self.heads[layer] or start + raw.shape[1] <= self.turn_on:
                    return raw
                pos = torch.arange(start + 1, start + raw.shape[1] + 1, device=raw.device, dtype=torch.float32)
                gamma = gamma_schedule(pos, self.turn_on, self.exponent)
                mask = self._mask(layer, raw.shape[-1], raw.device)[None, None, :]
                scale = torch.where(mask, gamma[None, :, None], 1.0)
                return rescale_beta_logits(raw, scale).to(raw.dtype)

            def a_hook(module, args, raw, layer=layer, attn=attn):
                start = self.positions_a[layer]
                self.positions_a[layer] += raw.shape[1]
                if self.arm in ("baseline", "beta_only") or not self.heads[layer] or start + raw.shape[1] <= self.turn_on:
                    return raw
                pos = torch.arange(start + 1, start + raw.shape[1] + 1, device=raw.device, dtype=torch.float32)
                mask = self._mask(layer, raw.shape[-1], raw.device)[None, None, :]
                if self.arm == "beta_alpha1":
                    scale = torch.where(mask & (pos[None, :, None] > self.turn_on), 0.0, 1.0)
                elif self.arm == "coupled_eq":
                    gamma = gamma_schedule(pos, self.turn_on, self.exponent)
                    scale = torch.where(mask, gamma[None, :, None], 1.0)
                else:
                    return raw
                return rescale_alpha_raw_logits(raw, attn.A_log, attn.dt_bias, scale).to(raw.dtype)

            self.handles.append(attn.b_proj.register_forward_hook(b_hook))
            self.handles.append(attn.a_proj.register_forward_hook(a_hook))
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def predict_batch_legacy(
    model,
    values: torch.Tensor,
    histories: list[int],
    chunk: int,
    gate_hook: CoupledEqLegacyHook | None = None,
    norm_logger: NormLogger | None = None,
) -> torch.Tensor:
    """Streaming cached evaluation for legacy `Forecaster` with optional H1 hooks."""
    from forecast_eval_stream import transition_tokens

    prediction = values.new_empty((len(values), len(histories)), dtype=torch.float32)
    cache = None
    last = 0
    for j, history in enumerate(histories):
        while last < history:
            stop = min(history, last + chunk)
            if norm_logger is not None:
                norm_logger.set_offset(last)
            pred, cache = model(
                transition_tokens(values, last, stop),
                states=cache,
                return_state=True,
                gate_hook=gate_hook,
                norm_logger=norm_logger,
            )
            last = stop
        prediction[:, j] = pred[:, -1]
    return prediction


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
