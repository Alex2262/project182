"""Local CPU experiment suite for Hypotheses H1 and H2 (no Modal required).

Trains 3 seeds (185, 186, 188) of the 2x64 pure-PyTorch GDN (`src/forecast_models.py`)
plus 1 Transformer NoPE control on 128-step AR(1) streams, then runs:
  - H1 Phase 1A: 32-series state-norm & readout-norm audit (baseline, beta_only, beta_alpha1, coupled_eq)
  - H1 Phase 1B: Diagnostic head classification, dev sweep (T0, p, scope), untouched confirmation (seed 991205)
  - H2a: Bayes-aligned input perturbation gain (recent vs oldest band)
  - H2b: Non-stationary regime-shift AR(1) stability-plasticity test (a switches at t=1024)
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "exp_h1_coupled_eq"))

from forecast_beta_schedule import alpha_half_lives
from forecast_data import posterior_moments, references, sample_streams
from forecast_models_h1 import Forecaster
from h1_coupled_eq import (
    ARMS,
    CoupledEqLegacyHook,
    NormLogger,
    predict_batch_legacy,
    save_csv,
    save_json,
)

GDN_CFG = {
    "family": "gated_deltanet",
    "width": 64,
    "layers": 2,
    "heads": 4,
    "key_dim": 16,
    "chunk_size": 64,
}
TF_CFG = {
    "family": "transformer_nope",
    "width": 64,
    "layers": 2,
    "heads": 4,
    "chunk_size": 64,
}
DATA_BOUND = 0.95
DATA_NOISE = 0.5


def train_model(cfg: dict, seed: int, steps: int, batch_size: int, seq_len: int, lr: float, ckpt_path: Path):
    if ckpt_path.exists():
        print(f"[train] Loading cached {ckpt_path}", flush=True)
        model = Forecaster(cfg)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()
        return model

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Forecaster(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    warmup = max(1, steps // 10)
    rng_seed_base = 410000000 + seed * 10000

    t0 = time.monotonic()
    model.train()
    for step in range(1, steps + 1):
        # Cosine schedule with linear warmup
        if step <= warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        stream = sample_streams(rng_seed_base + step, batch_size, seq_len, DATA_BOUND, DATA_NOISE)
        vals = stream["values"]
        tokens = torch.from_numpy(np.stack((vals[:, :-2], vals[:, 1:-1]), axis=-1).astype(np.float32))
        targets = torch.from_numpy(vals[:, 2:].astype(np.float32))

        opt.zero_grad(set_to_none=True)
        preds = model(tokens)
        loss = F.mse_loss(preds, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == steps:
            print(
                f"[train {cfg['family']} s{seed}] step {step}/{steps} loss={loss.item():.4f} "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    model.eval()
    return model


@torch.no_grad()
def classify_slow_heads(model: Forecaster, threshold: int = 256):
    """Classify slow heads using label-free alpha half-life on disjoint seed 93091003."""
    data = sample_streams(93091003, 32, 2048, DATA_BOUND, DATA_NOISE)
    vals = torch.from_numpy(data["values"].astype(np.float32))
    tokens = torch.stack((vals[:, :-2], vals[:, 1:-1]), dim=-1)

    logs_per_layer = []
    # Capture log_alpha from each layer
    def capture_hook(layer_idx, log_alpha, beta):
        while len(logs_per_layer) <= layer_idx:
            logs_per_layer.append([])
        logs_per_layer[layer_idx].append(log_alpha.detach().cpu().numpy())
        return log_alpha, beta

    _ = model(tokens, gate_hook=capture_hook)
    selected = []
    summary = []
    for layer_idx, chunks in enumerate(logs_per_layer):
        la = np.concatenate(chunks, axis=1)  # (32, 2048, 4)
        res = alpha_half_lives(la, [512, 1024, 1536], threshold=threshold)
        res["layer"] = layer_idx
        res["mean_alpha"] = np.exp(la.astype(np.float64)).mean(axis=(0, 1)).tolist()
        selected.append(res["selected_heads"])
        summary.append(res)
    return selected, summary


@torch.no_grad()
def eval_transformer_prefixes(model: Forecaster, values: torch.Tensor, histories: list[int]) -> np.ndarray:
    """Transformer NoPE must be evaluated on fresh prefixes (no recurrent cache)."""
    preds = np.empty((len(values), len(histories)), dtype=np.float32)
    for j, h in enumerate(histories):
        tok = torch.stack((values[:, :h], values[:, 1:h + 1]), dim=-1)
        out = []
        for lo in range(0, len(values), 32):
            out.append(model(tok[lo:lo + 32])[:, -1].cpu())
        preds[:, j] = torch.cat(out, dim=0).numpy()
    return preds


def run_all(out_dir: Path, steps: int = 800):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    seeds = [185, 186, 188]
    gdn_models = {
        s: train_model(GDN_CFG, s, steps=steps, batch_size=32, seq_len=128, lr=1e-3, ckpt_path=ckpt_dir / f"gdn_s{s}.pt")
        for s in seeds
    }
    tf_model = train_model(TF_CFG, 185, steps=steps, batch_size=32, seq_len=128, lr=1e-3, ckpt_path=ckpt_dir / "tf_s185.pt")

    # 1. Head classification (disjoint diagnostic split seed 93091003)
    head_selections = {}
    head_summaries = {}
    for s, m in gdn_models.items():
        sel, summ = classify_slow_heads(m, threshold=256)
        head_selections[s] = sel
        head_summaries[s] = summ
        print(f"[heads s{s}] selected slow heads (half-life > 256): {sel}", flush=True)
    save_json(out_dir / "head_selection.json", {str(k): v for k, v in head_summaries.items()})

    # 2. H1 Phase 1A: State-Norm Audit (32 series, seed 93091003, up to 2048 steps)
    hs_1a = [64, 128, 256, 512, 1024, 2048]
    d1a = sample_streams(93091003, 32, max(hs_1a), DATA_BOUND, DATA_NOISE)
    r1a = references(d1a["values"], hs_1a, DATA_BOUND, DATA_NOISE)
    o1a = d1a["theta"][:, None] * d1a["values"][:, hs_1a]
    v1a = torch.from_numpy(d1a["values"].astype(np.float32))

    rows_1a, norm_rows_1a = [], []
    for s, m in gdn_models.items():
        sel = head_selections[s]
        for arm in ARMS:
            hook = CoupledEqLegacyHook(2, 4, sel, arm, turn_on=128, exponent=1.0)
            logger = NormLogger(hs_1a)
            pred = predict_batch_legacy(m, v1a, hs_1a, chunk=64, gate_hook=hook, norm_logger=logger).numpy()
            for j, h in enumerate(hs_1a):
                rows_1a.append({
                    "seed": s, "arm": arm, "history": h,
                    "oracle_mse": float(np.mean((pred[:, j] - o1a[:, j]) ** 2)),
                    "bayes_mse": float(np.mean((r1a["bayes_mean"][:, j] - o1a[:, j]) ** 2)),
                })
                for layer_idx in range(2):
                    s_norm, sq_norm = logger.records[(layer_idx, h)]
                    for head_idx in range(4):
                        norm_rows_1a.append({
                            "seed": s, "arm": arm, "history": h,
                            "layer": layer_idx, "head": head_idx,
                            "is_slow": head_idx in sel[layer_idx],
                            "state_frobenius_norm": float(s_norm[:, head_idx].mean()),
                            "readout_norm": float(sq_norm[:, head_idx].mean()),
                        })
    save_csv(out_dir / "phase1a_mse.csv", rows_1a)
    save_csv(out_dir / "phase1a_norms.csv", norm_rows_1a)
    print("[phase1a] Saved phase1a_mse.csv and phase1a_norms.csv", flush=True)

    # 3. H1 Phase 1B Dev Sweep (seed 777, 128 series, up to 2048 steps)
    hs_dev = [64, 128, 256, 512, 1024, 2048]
    d_dev = sample_streams(777, 128, max(hs_dev), DATA_BOUND, DATA_NOISE)
    r_dev = references(d_dev["values"], hs_dev, DATA_BOUND, DATA_NOISE)
    o_dev = d_dev["theta"][:, None] * d_dev["values"][:, hs_dev]
    v_dev = torch.from_numpy(d_dev["values"].astype(np.float32))
    bayes_dev = [float(np.mean((r_dev["bayes_mean"][:, j] - o_dev[:, j]) ** 2)) for j in range(len(hs_dev))]

    tf_dev_pred = eval_transformer_prefixes(tf_model, v_dev, [64, 128, 256, 512, 1024])
    tf_dev_rows = [
        {"history": h, "oracle_mse": float(np.mean((tf_dev_pred[:, j] - o_dev[:, j]) ** 2)), "bayes_mse": bayes_dev[j]}
        for j, h in enumerate([64, 128, 256, 512, 1024])
    ]
    save_csv(out_dir / "transformer_dev.csv", tf_dev_rows)

    dev_rows = []
    sweep_cfgs = [("baseline", 0, 0.0, "none")]
    for t0 in [64, 128, 256]:
        sweep_cfgs.append(("beta_only", t0, 1.0, "slow_heads_only"))
        sweep_cfgs.append(("beta_alpha1", t0, 1.0, "slow_heads_only"))
        for exp in [0.5, 0.75, 1.0]:
            for sc in ["slow_heads_only", "all_heads"]:
                sweep_cfgs.append(("coupled_eq", t0, exp, sc))

    for s, m in gdn_models.items():
        sel = head_selections[s]
        for arm, t0, exp, sc in sweep_cfgs:
            heads = [list(range(4)) for _ in range(2)] if sc == "all_heads" else sel
            hook = CoupledEqLegacyHook(2, 4, heads, arm, turn_on=t0, exponent=exp)
            pred = predict_batch_legacy(m, v_dev, hs_dev, chunk=64, gate_hook=hook).numpy()
            for j, h in enumerate(hs_dev):
                dev_rows.append({
                    "seed": s, "arm": arm, "turn_on": t0, "exponent": exp,
                    "scope": sc, "history": h,
                    "oracle_mse": float(np.mean((pred[:, j] - o_dev[:, j]) ** 2)),
                    "bayes_mse": bayes_dev[j],
                })
    save_csv(out_dir / "phase1b_dev.csv", dev_rows)

    # Lock best coupled_eq config on dev at max horizon (2048)
    by_cfg = {}
    for r in dev_rows:
        if r["arm"] == "coupled_eq" and r["history"] == 2048:
            by_cfg.setdefault((r["turn_on"], r["exponent"], r["scope"]), []).append(r["oracle_mse"])
    best_t0, best_exp, best_scope = min(by_cfg.items(), key=lambda kv: float(np.mean(kv[1])))[0]
    print(f"[phase1b] Locked dev config: T0={best_t0}, p={best_exp}, scope={best_scope}", flush=True)
    save_json(out_dir / "locked_config.json", {
        "turn_on": best_t0, "exponent": best_exp, "scope": best_scope,
        "confirmation_seed": 991205, "confirmation_series": 256,
    })

    # 4. Untouched Confirmation (seed 991205, 256 series, up to 2048 steps)
    d_conf = sample_streams(991205, 256, max(hs_dev), DATA_BOUND, DATA_NOISE)
    r_conf = references(d_conf["values"], hs_dev, DATA_BOUND, DATA_NOISE)
    o_conf = d_conf["theta"][:, None] * d_conf["values"][:, hs_dev]
    v_conf = torch.from_numpy(d_conf["values"].astype(np.float32))
    conf_rows = []
    for s, m in gdn_models.items():
        sel = head_selections[s]
        for arm, t0, exp, sc in [
            ("baseline", 0, 0.0, "none"),
            ("beta_only", best_t0, best_exp, best_scope),
            ("beta_alpha1", best_t0, best_exp, best_scope),
            ("coupled_eq", best_t0, best_exp, best_scope),
        ]:
            heads = [list(range(4)) for _ in range(2)] if sc == "all_heads" else sel
            hook = CoupledEqLegacyHook(2, 4, heads, arm, turn_on=t0, exponent=exp)
            pred = predict_batch_legacy(m, v_conf, hs_dev, chunk=64, gate_hook=hook).numpy()
            for j, h in enumerate(hs_dev):
                conf_rows.append({
                    "seed": s, "arm": arm, "turn_on": t0, "exponent": exp,
                    "scope": sc, "history": h,
                    "oracle_mse": float(np.mean((pred[:, j] - o_conf[:, j]) ** 2)),
                    "bayes_mse": float(np.mean((r_conf["bayes_mean"][:, j] - o_conf[:, j]) ** 2)),
                })
    save_csv(out_dir / "phase1b_confirmation.csv", conf_rows)
    print("[phase1b] Saved phase1b_confirmation.csv", flush=True)

    # 5. H2a: Bayes-aligned Perturbation Gain (64 series, history=1024, bands [768:1024] recent vs [1:256] oldest)
    h_pert = 1024
    eps = 0.015
    d_p = sample_streams(93090003, 64, h_pert, DATA_BOUND, DATA_NOISE)
    vals_p = d_p["values"][:, :h_pert + 1].astype(np.float32)

    def bayes_forecast(v_np):
        x = v_np[:, :-1].astype(np.float64)
        y = v_np[:, 1:].astype(np.float64)
        mean, _ = posterior_moments((x * x).sum(1), (x * y).sum(1), DATA_BOUND, DATA_NOISE)
        return mean * v_np[:, -1].astype(np.float64)

    # Compute exact finite-difference Bayes gradient direction in each band
    pert_rows = []
    rng = np.random.default_rng(42)
    bands = [("recent_1_256", 768, 1024), ("oldest_768_1023", 1, 257)]
    for bname, lo_idx, hi_idx in bands:
        # Random Rademacher direction in band, scaled to unit RMS
        raw_dir = rng.choice([-1.0, 1.0], size=(64, hi_idx - lo_idx)).astype(np.float32)
        v_plus = vals_p.copy()
        v_minus = vals_p.copy()
        v_plus[:, lo_idx:hi_idx] += eps * raw_dir
        v_minus[:, lo_idx:hi_idx] -= eps * raw_dir
        b_resp = 0.5 * (bayes_forecast(v_plus) - bayes_forecast(v_minus))

        for s, m in gdn_models.items():
            sel = head_selections[s]
            for arm in ("baseline", "coupled_eq"):
                heads = [list(range(4)) for _ in range(2)] if best_scope == "all_heads" else sel
                h_plus = CoupledEqLegacyHook(2, 4, heads, arm, turn_on=best_t0, exponent=best_exp)
                h_minus = CoupledEqLegacyHook(2, 4, heads, arm, turn_on=best_t0, exponent=best_exp)
                p_plus = predict_batch_legacy(m, torch.from_numpy(v_plus), [h_pert], 64, gate_hook=h_plus)[:, 0].numpy()
                p_minus = predict_batch_legacy(m, torch.from_numpy(v_minus), [h_pert], 64, gate_hook=h_minus)[:, 0].numpy()
                r_resp = 0.5 * (p_plus - p_minus)
                gain = float(np.dot(r_resp, b_resp) / max(1e-12, np.dot(b_resp, b_resp)))
                pert_rows.append({
                    "seed": s, "arm": arm, "band": bname, "aligned_gain": gain,
                    "rms_ratio": float(np.sqrt(np.mean(r_resp ** 2)) / max(1e-12, np.sqrt(np.mean(b_resp ** 2)))),
                })
    save_csv(out_dir / "h2a_perturbation_gain.csv", pert_rows)
    print("[h2a] Saved h2a_perturbation_gain.csv", flush=True)

    # 6. H2b: Non-stationary Regime-Shift AR(1) (a switches at t=1024)
    n_reg, t_max, t_switch = 128, 2048, 1024
    rng_reg = np.random.default_rng(888123)
    a1 = rng_reg.uniform(-DATA_BOUND, DATA_BOUND, n_reg)
    a2 = rng_reg.uniform(-DATA_BOUND, DATA_BOUND, n_reg)
    noise_reg = rng_reg.normal(scale=DATA_NOISE, size=(t_max + 1, n_reg))
    vals_reg = np.zeros((n_reg, t_max + 2), dtype=np.float64)
    a_true = np.zeros((n_reg, t_max + 2), dtype=np.float64)
    for t in range(t_max + 1):
        coef = a1 if t < t_switch else a2
        a_true[:, t] = coef
        vals_reg[:, t + 1] = coef * vals_reg[:, t] + noise_reg[t]

    hs_reg = [512, 1024, 1088, 1280, 1536, 2048]
    v_reg_t = torch.from_numpy(vals_reg.astype(np.float32))
    o_reg = a_true[:, hs_reg] * vals_reg[:, hs_reg]

    reg_rows = []
    for s, m in gdn_models.items():
        sel = head_selections[s]
        for arm in ("baseline", "beta_only", "coupled_eq"):
            heads = [list(range(4)) for _ in range(2)] if best_scope == "all_heads" else sel
            hook = CoupledEqLegacyHook(2, 4, heads, arm, turn_on=best_t0, exponent=best_exp)
            pred = predict_batch_legacy(m, v_reg_t, hs_reg, chunk=64, gate_hook=hook).numpy()
            for j, h in enumerate(hs_reg):
                reg_rows.append({
                    "seed": s, "arm": arm, "history": h, "post_switch": h > t_switch,
                    "oracle_mse": float(np.mean((pred[:, j] - o_reg[:, j]) ** 2)),
                })
    save_csv(out_dir / "h2b_regime_shift.csv", reg_rows)
    print("[h2b] Saved h2b_regime_shift.csv", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/2026-12-h1-coupled-eq")
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    run_all(args.out_dir, steps=args.steps)
