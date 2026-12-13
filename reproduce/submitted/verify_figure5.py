"""Recompute all 16 points in Figure 5's validation panel from individual forecasts."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def main():
    archive = HERE / "figure5-validation.npz"
    metadata = json.loads((HERE / "figure5-validation-provenance.json").read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != metadata["packaged_predictions_sha256"]:
        raise ValueError("Figure 5 validation forecasts have changed")
    curves = json.loads((HERE.parent / "v2/data/validation_curves.json").read_text())
    catalog = json.loads((HERE / "figure5-checkpoints.json").read_text())
    for entry in catalog:
        model = metadata["members"][entry["prediction_key"]]
        if model["source_checkpoint_sha256"] != entry["source_sha256"]:
            raise ValueError(f"Original checkpoint hash disagrees for {entry['filename']}")
    expected = {
        f"{r['family']}_s{r['seed']}_step{r['step']}": r["mse"]
        for r in curves
        if r["target"] == "noisy" and r["train_length"] == 512 and r["history"] == 65536
    }
    with np.load(archive, allow_pickle=False) as forecasts:
        keys = set(forecasts.files) - {"oracle", "histories"}
        if len(expected) != 16 or keys != set(expected) or keys != set(metadata["members"]):
            raise ValueError("Figure 5 requires four checkpoints for each of two models and two seeds")
        index, = np.flatnonzero(forecasts["histories"] == 65536)
        oracle = forecasts["oracle"][:, index]
        if oracle.shape != (128,):
            raise ValueError("Expected the 128 validation series in the submitted Figure 5")
        for key, target in expected.items():
            np.testing.assert_equal(forecasts[key].shape, forecasts["oracle"].shape)
            mse = np.mean((forecasts[key][:, index] - oracle) ** 2)
            np.testing.assert_allclose(mse, target, rtol=1e-10, atol=1e-12, err_msg=key)
    print("Figure 5 validation: all 16 reported errors reproduced from 128 series.")


if __name__ == "__main__":
    main()
