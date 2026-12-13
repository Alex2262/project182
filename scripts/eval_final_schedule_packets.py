"""Evaluate frozen full-scale GDN schedule checkpoints on the V2 packet comparisons."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ar1_strength_sweep_inputs import BRANCHES, StrengthSweepData, raw_hash

PAPER = ROOT / "report/v2/data/decay_full_scale"
NATURAL = ROOT / "results/2026-12-06-ar1-evidence-packet/cpu_inputs.json"
STRENGTH = ROOT / "results/2026-12-07-v2-strength-sweep/manifest.json"
HOOK_SHA256 = "1281cf78eae73512e6aa7373d813d1a637f89b089ace811e2d3dcea707637f91"
PREFIXES = (512, 8192)
SCALES = (0.8, 1.0, 1.2)
LAGS = (0, 8192)
ARMS = ("original_gdn", "test_coupled", "base", "coupled_train", "rls")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_inputs(directory):
    strength = StrengthSweepData(directory)
    archive = read(NATURAL)
    if strength.metadata != read(STRENGTH) or strength.n != archive["series_count"]:
        raise ValueError("Input bundle differs from the paper's released cohort")
    natural = {}
    for prefix in PREFIXES:
        for branch in BRANCHES:
            path = directory / f"natural_{prefix}_{branch}.npy"
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if (values.shape != (2048, prefix + 512 + max(LAGS) + 1)
                    or values.dtype != np.float32
                    or raw_hash(values) != archive["inputs_sha256"][str(prefix)][branch]):
                raise ValueError(f"Frozen natural packet input changed: {path}")
            natural[prefix, branch] = values
    if strength.metadata["path_sha256"]["1.0"] != archive["inputs_sha256"]["8192"]:
        raise ValueError("The unit-strength path must coincide with the long natural packet")
    return natural, strength


def checkpoint_provenance(arm, seed, weights, replication_manifest):
    training_manifest_sha = ""
    run_id = ""
    origin = "archived_v2"
    if replication_manifest is not None:
        if arm == "original_gdn":
            raise ValueError("original_gdn is reserved for Alex's archived native weights")
        row = read(replication_manifest)
        training_arm = "base" if arm == "test_coupled" else arm
        origin = "independent_replication"
        if (row["arm"] != training_arm or row["seed"] != seed or row["completed_steps"] != 2500
                or row["checkpoint_origin"] != origin or not row.get("replication_run_id")):
            raise ValueError("Replication manifest is for another training run")
        run_id = row["replication_run_id"]
        training_manifest_sha = digest(replication_manifest)
        expected_sha = row["checkpoint_sha256"]
        decay = row["decay"]
    elif arm in ("original_gdn", "test_coupled"):
        source = next(r for r in read(PAPER / "resolved_plan.json")["checkpoints"] if r["seed"] == seed)
        expected_sha = source["sha256"]
        training_arm, decay = "original", None
    else:
        train_rows = (r["manifest"] for r in read(PAPER / "manifests.json"))
        row = next(r for r in train_rows if r["arm"] == arm and r["seed"] == seed)
        expected_sha = row["checkpoint_sha256"]
        training_arm, decay = row["arm"], row["decay"]
    if training_arm != "original":
        if (decay["arm"] != training_arm or decay["t0"] != 16 or decay["p"] != 1
                or decay["heads"] != ("none" if training_arm == "base" else "half")):
            raise ValueError("Unexpected training decay settings")
    if digest(weights) != expected_sha:
        raise ValueError(f"Checkpoint bytes differ from the verified manifest for {weights}")
    return dict(checkpoint_origin=origin, checkpoint_sha256=expected_sha, training_arm=training_arm,
                training_manifest_sha256=training_manifest_sha, replication_run_id=run_id), decay


def load_model(args, expected_decay):
    import torch
    from forecast_decay_schedule import DecaySchedule, TRAIN_ARMS
    from forecast_reference import ReferenceForecaster

    if digest(ROOT / "src/forecast_decay_schedule.py") != HOOK_SHA256:
        raise ValueError("Schedule hook differs from git revision 1d208814c5649c987f95c02122e6e003062ef384")
    saved = torch.load(args.weights, map_location="cpu", weights_only=False)
    training, conf = saved["config"]["training"], saved["config"]["model"]
    if (saved["completed_steps"] != 2500 or training["seed"] != args.seed
            or tuple(training["lengths"]) != (512,) or training["batch_size"] != 256
            or training["learning_rate"] != 1e-4 or saved.get("decay") != expected_decay
            or (conf["family"], conf["layers"], conf["width"], conf["heads"], conf["key_dim"],
                conf["expand_v"], conf["precision"]) != ("gated_deltanet", 4, 256, 4, 64, 2, "bfloat16")):
        raise ValueError("Unexpected saved training configuration")
    model = ReferenceForecaster(conf).cuda().float()
    model.load_state_dict(saved["model"], strict=True)
    model.requires_grad_(False).eval()
    if args.arm == "test_coupled":
        locked = read(PAPER / "locked_test_time.json")["locked"]["coupled_eq"]
        if (locked["t0"], locked["p"]) != (1024, 0.5):
            raise ValueError("Unexpected locked test-time schedule")
        schedule = DecaySchedule(model, "all", "scaled", "scaled", locked["t0"], p=locked["p"])
    elif args.arm in ("coupled_train", "rls"):
        beta, alpha, heads, learned = TRAIN_ARMS[args.arm]
        schedule = DecaySchedule(model, heads, beta, alpha, expected_decay["t0"], p=expected_decay["p"],
                                 learned=learned, alpha_one_from_start=True)
    else:
        schedule = None
    return model, schedule


def predict(model, schedule, get_rows, prefix, batch, chunk):
    import torch
    from forecast_eval_stream import predict_batch

    # The original natural experiment read four times. Retain its chunk
    # boundaries for every condition, and release the two prespecified reads.
    reads = [prefix + 512 + delay for delay in (0, 512, 2048, 8192)]
    result = np.empty((2048, len(LAGS)), dtype=np.float32)
    for first in range(0, len(result), batch):
        rows = slice(first, min(len(result), first + batch))
        values = torch.tensor(get_rows(rows), device="cuda", dtype=torch.float32)
        full = predict_batch(model, values, reads, chunk)
        if schedule is not None and schedule.positions != [reads[-1]] * 4:
            raise RuntimeError("Schedule clock failed to advance over the complete independent branch")
        result[rows] = full[:, [0, -1]].float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite packet predictions")
    return result


def run(args):
    import torch
    from forecast_decay_schedule import precomputed_gate

    destination = args.out / f"{args.arm}_s{args.seed}.npz"
    if destination.exists():
        raise FileExistsError(destination)
    if args.batch < 1 or args.chunk < 1:
        raise ValueError("Batch size and chunk length must be positive")
    provenance, decay = checkpoint_provenance(args.arm, args.seed, args.weights, args.replication_manifest)
    natural, strength = load_inputs(args.inputs)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, schedule = load_model(args, decay)
    natural_pred = np.empty((2048, len(PREFIXES), len(BRANCHES), len(LAGS)), np.float32)
    strength_pred = np.empty((2048, len(SCALES), len(BRANCHES), len(LAGS)), np.float32)
    start = time.monotonic()
    # The full-scale schedule study used the precomputed fp32 log-gate in
    # every condition including unscheduled controls. The weights stay frozen.
    with torch.inference_mode(), precomputed_gate(), (schedule or nullcontext()):
        for j, branch in enumerate(BRANCHES):
            for i, prefix in enumerate(PREFIXES):
                natural_pred[:, i, j] = predict(model, schedule, natural[prefix, branch].__getitem__,
                                                prefix, args.batch, args.chunk)
                print(f"{args.arm} s{args.seed}: natural {prefix} {branch} done", flush=True)
            for i, scale in enumerate(SCALES):
                if scale == 1:
                    strength_pred[:, i, j] = natural_pred[:, -1, j]
                    continue
                def get_rows(rows):
                    return strength.packet(rows, scale, branch)
                strength_pred[:, i, j] = predict(model, schedule, get_rows, 8192, args.batch, args.chunk)
                print(f"{args.arm} s{args.seed}: strength {scale} {branch} done", flush=True)

    args.out.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, natural_pred=natural_pred, strength_pred=strength_pred, prefixes=PREFIXES,
                        lags=LAGS, scales=SCALES, branches=BRANCHES, series_id=np.arange(2048),
                        natural_inputs_sha256=json.dumps(read(NATURAL)["inputs_sha256"], sort_keys=True),
                        strength_inputs_sha256=strength.metadata["input_sha256"], seed=args.seed, arm=args.arm,
                        schedule_source_sha256=HOOK_SHA256, gate_path="precomputed_log_alpha",
                        torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                        elapsed_seconds=time.monotonic()-start, batch_size=args.batch, chunk_length=args.chunk,
                        **provenance)
    tmp.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--replication-manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(185, 186, 188))
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=4096)
    print(run(parser.parse_args()))
