"""Memory-mapped counterfactual AR(1) paths for the frozen five-strength evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
BRANCHES = ("original", "alternative")
PACKET_TIMES = (8704, 16896)
PREFIX = 8192


def raw_hash(array):
    sha = hashlib.sha256()
    # Stream row slabs. Hashes match C-contiguous raw bytes regardless of array strides.
    for i in range(0, len(array), 32):
        sha.update(memoryview(np.ascontiguousarray(array[i:i+32])).cast("B"))
    return sha.hexdigest()


def aggregate_hash(components):
    return hashlib.sha256(json.dumps(components, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class StrengthSweepData:
    """Use packet(ids, scale, branch) for a batch of raw scalar observations, including y0."""
    scales = SCALES
    branches = BRANCHES
    times = PACKET_TIMES

    def __init__(self, directory, verify=True):
        root = Path(directory)
        self.metadata = m = json.loads((root / "manifest.json").read_text())
        self.n = int(m["series_count"])
        if (m["protocol_id"] != "ar1_fixed_strength_v2" or self.n != 2048
                or m["scales"] != list(SCALES) or m["packet_times"] != list(PACKET_TIMES)):
            raise ValueError("Unexpected strength cohort")
        self.observed = np.load(root / "ordinary.npy", mmap_mode="r", allow_pickle=False)
        self.alternative = np.load(root / "alternative.npy", mmap_mode="r", allow_pickle=False)
        self.prefixes = {s: np.load(root / f"prefix_{s:.1f}.npy", mmap_mode="r", allow_pickle=False)
                         if s != 1.0 else self.observed[:, :PREFIX+1] for s in SCALES}
        with np.load(root / "reference.npz", allow_pickle=False) as z:
            self.references = z["bayes"].transpose(0, 1, 3, 2)
            self.prefix_sxx = z["prefix_sxx"]
            self.prefix_posterior_mean = z["prefix_posterior_mean"]
            for key, expected in (("series_id", np.arange(self.n)), ("branches", BRANCHES),
                                  ("scales", SCALES), ("delays", [0, 8192]),
                                  ("input_sha256", m["input_sha256"]),
                                  ("protocol_sha256", m["protocol_sha256"])):
                np.testing.assert_array_equal(z[key], expected, err_msg=key)
        if verify:
            actual = self.input_hashes()
            if aggregate_hash(actual) != m["input_sha256"] or actual != m["input_components"]:
                raise ValueError("Input component hashes disagree with verified manifest")
            if raw_hash(self.references.transpose(0, 1, 3, 2)) != m["references_sha256"]:
                raise ValueError("Bayes reference hash disagrees with verified manifest")
            if raw_hash(self.prefix_sxx) != m["prefix_sxx_sha256"]:
                raise ValueError("Measured prefix evidence hash disagrees with verified manifest")
            if raw_hash(self.prefix_posterior_mean) != m["prefix_posterior_mean_sha256"]:
                raise ValueError("Measured posterior means hash disagrees with verified manifest")
            anchors = self.references[:, [0, 4, 2], :, :]
            if raw_hash(anchors) != m["anchor_reference_sha256"]:
                raise ValueError("Anchored references differ from the original three-level table")

    def input_hashes(self):
        return {"ordinary": raw_hash(self.observed), "alternative": raw_hash(self.alternative),
                "prefix": {f"{s:.1f}": raw_hash(p) for s, p in self.prefixes.items()}}

    def packet(self, ids, scale, branch):
        if scale not in SCALES or branch not in BRANCHES:
            raise ValueError("Unknown strength or packet branch")
        y = self.observed[ids].copy()
        y[..., :PREFIX+1] = self.prefixes[scale][ids]
        if branch == "alternative":
            y[..., PREFIX:PACKET_TIMES[0]+1] = self.alternative[ids]
        return y
