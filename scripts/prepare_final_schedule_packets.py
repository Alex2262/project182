"""Prepare the paper's two frozen packet comparisons for independent inference."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ar1_packet_inputs import BRANCHES, PACKET, PREFIXES, build_inputs
from ar1_precision_inputs import _matched_history
from ar1_prefix_twin_inputs import sums
from ar1_strength_sweep_inputs import SCALES, StrengthSweepData, raw_hash
from forecast_bayes_targets import posterior_mean


def prepare(out, strength_cache):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    natural = ROOT / "results/2026-12-06-ar1-evidence-packet/cpu_inputs.json"
    natural_hashes = json.loads(natural.read_text())["inputs_sha256"]
    strength = ROOT / "results/2026-12-07-v2-strength-sweep"

    def verify(folder):
        dataset = StrengthSweepData(folder, verify=True)
        expected = json.loads((strength / "manifest.json").read_text())
        if dataset.metadata != expected:
            raise ValueError("Prepared strength protocol differs from the published version")
        for p in PREFIXES:
            for b in BRANCHES:
                path = np.load(folder / f"natural_{p}_{b}.npy", mmap_mode="r")
                if raw_hash(path) != natural_hashes[str(p)][b]:
                    raise ValueError(f"Natural packet input differs at {p}/{b}")

    if out.exists():
        verify(out)
        return
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="schedule-inputs-") as tmp:
        staging = Path(tmp) / "inputs"
        staging.mkdir()
        protocol = json.loads((ROOT / "config/evaluation/ar1_comparison_v1.json").read_text())
        with np.load(ROOT / protocol["reference_source"], allow_pickle=False) as ref:
            data, metadata = build_inputs(protocol, ref)
        if metadata["inputs_sha256"] != natural_hashes:
            raise ValueError("Regenerated natural packets differ from the published observations")
        for p in PREFIXES:
            for b in BRANCHES:
                np.save(staging / f"natural_{p}_{b}.npy", data["paths"][p][b])
        if strength_cache is None:
            prefix = max(PREFIXES)
            observed = data["paths"][prefix]["original"]
            np.save(staging / "ordinary.npy", observed)
            np.save(staging / "alternative.npy", data["paths"][prefix]["alternative"][:, prefix:prefix+PACKET+1])
            for scale in SCALES:
                if scale == 1.:
                    continue
                path = np.lib.format.open_memmap(staging / f"prefix_{scale:.1f}.npy",
                                                 mode="w+", dtype=np.float32, shape=(len(observed), prefix+1))
                for first in range(0, len(observed), 32):
                    rows = slice(first, first+32)
                    base = observed[rows, :prefix+1].astype(np.float64)
                    path[rows], _ = _matched_history(base, scale, posterior_mean(*sums(base)), .95, .5)
                path.flush()
        else:
            for filename in ("alternative.npy", "ordinary.npy", "prefix_0.8.npy",
                             "prefix_0.9.npy", "prefix_1.1.npy", "prefix_1.2.npy"):
                shutil.copyfile(strength_cache / filename, staging / filename)
        for filename in ("manifest.json", "reference.npz"):
            shutil.copyfile(strength / filename, staging / filename)
        verify(staging)
        staging.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strength-cache", type=Path, help="Existing five-strength observation arrays")
    args = parser.parse_args()
    prepare(args.out, args.strength_cache)
    print(f"Verified both packet protocols on all 2048 series in {args.out}")
