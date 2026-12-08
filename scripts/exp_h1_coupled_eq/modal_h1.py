"""Modal A100-80GB runner for Hypothesis H1 (Coupled State-Norm Equilibrium Annealing).

Usage:
  MODAL_PROFILE=alexander-tian modal run scripts/exp_h1_coupled_eq/modal_h1.py --action phase1a
  MODAL_PROFILE=alexander-tian modal run scripts/exp_h1_coupled_eq/modal_h1.py --action phase1b
"""
import json
import os
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[2]
PROFILE = "alexander-tian"
SOURCES = [
    "forecast_data.py",
    "forecast_reference.py",
    "forecast_fixed512_data.py",
    "forecast_fixed512_train.py",
    "forecast_selective_reset.py",
    "forecast_replay_reference.py",
    "forecast_component_adapt.py",
    "forecast_eval_stream.py",
    "forecast_matched_baseline_eval.py",
    "forecast_beta_schedule.py",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==5.6.2",
        "flash-linear-attention==0.6.0",
        "fla-core==0.6.0",
        "numpy==2.2.6",
        "scipy==1.16.3",
        "PyYAML==6.0.3",
    )
    .pip_install("triton==3.7.1")
    .env({
        "PYTHONPATH": "/root/project/src:/root/project/scripts/exp_h1_coupled_eq",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "FLA_CONV_BACKEND": "triton",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRITON_CACHE_DIR": "/tmp/reference-benchmark-triton",
        "TRITON_F32_DEFAULT": "ieee",
    })
)
if modal.is_local():
    for name in SOURCES:
        image = image.add_local_file(ROOT / "src" / name, remote_path=f"/root/project/src/{name}")
    image = image.add_local_file(
        ROOT / "scripts/exp_h1_coupled_eq/h1_coupled_eq.py",
        remote_path="/root/project/scripts/exp_h1_coupled_eq/h1_coupled_eq.py",
    )

volume = modal.Volume.from_name("project182-artifacts", create_if_missing=False, version=2)
app = modal.App("project182-h1-coupled-eq")


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=4,
    memory=24576,
    timeout=3600,
    retries=0,
    max_containers=1,
    volumes={"/artifacts": volume},
)
def run_h1_remote(plan: dict, stage: str):
    import hashlib
    import time
    import numpy as np
    import torch
    from forecast_data import sample_streams, references
    from forecast_reference import ReferenceForecaster
    from forecast_eval_stream import predict_batch, transition_tokens
    from forecast_matched_baseline_eval import prepare_cohort
    from forecast_beta_schedule import profile as profile_heads
    from h1_coupled_eq import ARMS, CoupledEqReferenceController, save_csv, save_json

    volume.reload()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    out = Path("/artifacts/exp_h1_coupled_eq") / stage
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + 3500

    p = plan["comparison_protocol"]
    hs = p["histories"]

    if stage == "phase1a":
        # 32-series state-norm audit on canonical gdn512 checkpoints
        data = sample_streams(93091003, 32, max(hs), p["data"]["bound"], p["data"]["noise_std"])
        ref = references(data["values"], hs, p["data"]["bound"], p["data"]["noise_std"])
        oracle = data["theta"][:, None] * data["values"][:, hs]
        values = torch.from_numpy(data["values"].astype(np.float32)).cuda()
        rows = []
        norm_rows = []
        for cp in plan["checkpoints"]:
            saved = torch.load(cp["path"], map_location="cpu", weights_only=False)
            model = ReferenceForecaster(cp["model"]).cuda().float()
            model.load_state_dict(saved["model"])
            del saved
            model.eval()
            model.requires_grad_(False)
            head_info, _ = profile_heads(model, plan, deadline)
            selected = [r["selected_heads"] for r in head_info]

            # Neutral hook equivalence check
            plain = predict_batch(model, values[:2], [512, 1024], 4096, deadline)
            with CoupledEqReferenceController(model, [[0, 1, 2, 3]] * 4, "baseline", 512, 1.0):
                neutral = predict_batch(model, values[:2], [512, 1024], 4096, deadline)
            assert torch.equal(plain, neutral), "Neutral hook equivalence failed!"

            for arm in ARMS:
                with CoupledEqReferenceController(model, selected, arm, 512, 1.0) as ctrl:
                    ctrl.reset()
                    cache = None
                    last = 0
                    preds = values.new_empty((len(values), len(hs)), dtype=torch.float32)
                    for j, h in enumerate(hs):
                        while last < h:
                            stop = min(h, last + 4096)
                            pred, cache = model(
                                transition_tokens(values, last, stop),
                                states=cache,
                                return_state=True,
                            )
                            last = stop
                        preds[:, j] = pred[:, -1]
                        # Log per-layer, per-head recurrent state Frobenius norm from cache
                        for layer_idx in range(len(model.backbone.layers)):
                            st = cache[layer_idx]["recurrent_state"]
                            s_norm = st.detach().float().norm(dim=(-2, -1)).mean(0).cpu().tolist()
                            for head_idx, val in enumerate(s_norm):
                                norm_rows.append({
                                    "seed": cp["seed"],
                                    "arm": arm,
                                    "history": h,
                                    "layer": layer_idx,
                                    "head": head_idx,
                                    "is_slow": head_idx in selected[layer_idx],
                                    "state_frobenius_norm": val,
                                })
                    pred_np = preds.cpu().numpy()
                    assert np.isfinite(pred_np).all()
                    for j, h in enumerate(hs):
                        rows.append({
                            "seed": cp["seed"],
                            "arm": arm,
                            "history": h,
                            "oracle_mse": float(np.mean((pred_np[:, j] - oracle[:, j]) ** 2)),
                            "bayes_mse": float(np.mean((ref["bayes_mean"][:, j] - oracle[:, j]) ** 2)),
                        })
        save_csv(out / "phase1a_mse.csv", rows)
        save_csv(out / "phase1a_norms.csv", norm_rows)
        volume.commit()
        return {"status": "finished", "stage": "phase1a", "elapsed": time.monotonic() - start}

    elif stage == "phase1b":
        prepared = prepare_cohort({
            "adapt_eval": {
                "test_seed": p["series_seed"],
                "test_series": p["series_count"],
                "histories": hs,
            },
            "data": p["data"],
            "comparison_protocol": p,
        })
        values = prepared["values"]
        oracle = prepared["data"]["oracle"]
        bayes_mse = [float(np.mean((prepared["data"]["bayes"][:, j] - oracle[:, j]) ** 2)) for j in range(len(hs))]

        dev_rows = []
        turn_ons = [256, 512, 1024]
        exponents = [0.5, 0.75, 1.0]
        scopes = ["slow_heads_only", "all_heads"]

        for cp in plan["checkpoints"]:
            saved = torch.load(cp["path"], map_location="cpu", weights_only=False)
            model = ReferenceForecaster(cp["model"]).cuda().float()
            model.load_state_dict(saved["model"])
            del saved
            model.eval()
            model.requires_grad_(False)
            head_info, _ = profile_heads(model, plan, deadline)
            selected = [r["selected_heads"] for r in head_info]

            # Baseline
            gpu_pred = torch.empty((len(values), len(hs)), device=values.device, dtype=torch.float32)
            for lo in range(0, len(values), 32):
                hi = min(lo + 32, len(values))
                gpu_pred[lo:hi] = predict_batch(model, values[lo:hi], hs, 4096, deadline)
            pred_np = gpu_pred.cpu().numpy()
            for j, h in enumerate(hs):
                dev_rows.append({
                    "seed": cp["seed"], "arm": "baseline", "turn_on": 0, "exponent": 0.0,
                    "scope": "none", "history": h,
                    "oracle_mse": float(np.mean((pred_np[:, j] - oracle[:, j]) ** 2)),
                    "bayes_mse": bayes_mse[j],
                })

            # Sweep coupled_eq (and beta_only at T0=512, p=1.0 for comparison)
            configs = [("beta_only", 512, 1.0, "slow_heads_only"), ("beta_alpha1", 512, 1.0, "slow_heads_only")]
            for t0 in turn_ons:
                for exp in exponents:
                    for sc in scopes:
                        configs.append(("coupled_eq", t0, exp, sc))

            for arm, t0, exp, sc in configs:
                heads = [list(range(4)) for _ in range(4)] if sc == "all_heads" else selected
                with CoupledEqReferenceController(model, heads, arm, t0, exp) as ctrl:
                    for lo in range(0, len(values), 32):
                        ctrl.reset()
                        hi = min(lo + 32, len(values))
                        gpu_pred[lo:hi] = predict_batch(model, values[lo:hi], hs, 4096, deadline)
                pred_np = gpu_pred.cpu().numpy()
                for j, h in enumerate(hs):
                    dev_rows.append({
                        "seed": cp["seed"], "arm": arm, "turn_on": t0, "exponent": exp,
                        "scope": sc, "history": h,
                        "oracle_mse": float(np.mean((pred_np[:, j] - oracle[:, j]) ** 2)),
                        "bayes_mse": bayes_mse[j],
                    })

        save_csv(out / "phase1b_dev.csv", dev_rows)

        # Lock best coupled_eq config by mean 64k oracle MSE on dev
        max_h = max(hs)
        coupled_64k = [r for r in dev_rows if r["arm"] == "coupled_eq" and r["history"] == max_h]
        by_cfg = {}
        for r in coupled_64k:
            key = (r["turn_on"], r["exponent"], r["scope"])
            by_cfg.setdefault(key, []).append(r["oracle_mse"])
        best_cfg = min(by_cfg.items(), key=lambda kv: float(np.mean(kv[1])))[0]
        best_t0, best_exp, best_scope = best_cfg

        # Untouched confirmation cohort: 512 series, seed 991205
        conf_data = sample_streams(991205, 512, max(hs), p["data"]["bound"], p["data"]["noise_std"])
        conf_ref = references(conf_data["values"], hs, p["data"]["bound"], p["data"]["noise_std"])
        conf_oracle = conf_data["theta"][:, None] * conf_data["values"][:, hs]
        conf_values = torch.from_numpy(conf_data["values"].astype(np.float32)).cuda()
        conf_rows = []
        for cp in plan["checkpoints"]:
            saved = torch.load(cp["path"], map_location="cpu", weights_only=False)
            model = ReferenceForecaster(cp["model"]).cuda().float()
            model.load_state_dict(saved["model"])
            del saved
            model.eval()
            model.requires_grad_(False)
            head_info, _ = profile_heads(model, plan, deadline)
            selected = [r["selected_heads"] for r in head_info]

            for arm, t0, exp, sc in [
                ("baseline", 0, 0.0, "none"),
                ("beta_only", best_t0, best_exp, best_scope),
                ("coupled_eq", best_t0, best_exp, best_scope),
            ]:
                heads = [list(range(4)) for _ in range(4)] if sc == "all_heads" else selected
                gpu_pred = torch.empty((len(conf_values), len(hs)), device=conf_values.device, dtype=torch.float32)
                with CoupledEqReferenceController(model, heads, arm, t0, exp) as ctrl:
                    for lo in range(0, len(conf_values), 32):
                        ctrl.reset()
                        hi = min(lo + 32, len(conf_values))
                        gpu_pred[lo:hi] = predict_batch(model, conf_values[lo:hi], hs, 4096, deadline)
                pred_np = gpu_pred.cpu().numpy()
                for j, h in enumerate(hs):
                    conf_rows.append({
                        "seed": cp["seed"], "arm": arm, "turn_on": t0, "exponent": exp,
                        "scope": sc, "history": h,
                        "oracle_mse": float(np.mean((pred_np[:, j] - conf_oracle[:, j]) ** 2)),
                        "bayes_mse": float(np.mean((conf_ref["bayes_mean"][:, j] - conf_oracle[:, j]) ** 2)),
                    })
        save_csv(out / "phase1b_confirmation.csv", conf_rows)
        save_json(out / "locked_config.json", {
            "turn_on": best_t0, "exponent": best_exp, "scope": best_scope,
            "confirmation_seed": 991205, "confirmation_series": 512,
        })
        volume.commit()
        return {"status": "finished", "stage": "phase1b", "locked": best_cfg, "elapsed": time.monotonic() - start}


@app.local_entrypoint()
def main(action: str = "phase1a"):
    plan = json.loads((ROOT / "config/evaluation/beta_schedule_approved.json").read_text())
    res = run_h1_remote.remote(plan, action)
    print(json.dumps(res, indent=2))
