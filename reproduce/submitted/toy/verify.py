"""Recompute the section 4.5 comparisons from the archived per-seed summaries."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_result(name):
    return json.loads((HERE / "results" / name).read_text())


def verify():
    for relative_path, digest in json.loads((HERE / "checksums.json").read_text()).items():
        data = (HERE / relative_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Archive checksum mismatch: {relative_path}")

    print("Trained 2×64 toy: MSE at history 2048 against the oracle mean")
    print("seed      base      clock    counter       gate   counter/base  below clock")
    for seed in (1, 2):
        arms = ["base", "pos", "evid"]
        if seed == 1:
            arms.append("gate")
        results = {arm: read_result(f"su/{arm}_s{seed}.json") for arm in arms}
        for result in results.values():
            if set(result) != {"128", "512", "1024", "2048"}:
                raise ValueError("Unexpected toy evaluation lengths")
            for position, row in result.items():
                if row["bayes"] != results["base"][position]["bayes"] or not row["model"] > 0:
                    raise ValueError("Inconsistent toy reference or model error")
        mse = {arm: run["2048"]["model"] for arm, run in results.items()}
        gate = f"{mse['gate']:.7f}" if seed == 1 else "        –"
        print(f"{seed:>4}  {mse['base']:.7f}  {mse['pos']:.7f}  {mse['evid']:.7f}"
              f"  {gate}      {mse['evid']/mse['base']:.5f}      {1-mse['evid']/mse['pos']:.2%}")

    print("\nFrozen 4×128 toy: strong vs. weak priors, all four archived seeds")
    print("seed    strong/weak total−1   counter reduction   clock reduction   difference (pp)")
    reference = None
    for seed in range(1, 5):
        run = read_result(f"ev/exp8_s{seed}.json")
        if reference is None:
            reference = run["bayes"]
        if reference != run["bayes"]:
            raise ValueError("Inconsistent frozen toy Bayes references")
        for variant, record in run.items():
            expected = 1 - record["resp"]["strong"] / record["resp"]["weak"]
            if not math.isclose(expected, record["reduction"], abs_tol=1e-12):
                raise ValueError(f"Stored response reduction differs for {variant}, seed {seed}")
        totals = run["evid"]["c_end"]
        total_change = totals["strong"] / totals["weak"] - 1
        counter = run["evid"]["reduction"]
        position = run["pos"]["reduction"]
        print(f"{seed:>4}               {total_change:7.3%}            {counter:7.3%}"
              f"           {position:7.3%}           {100*(counter-position):+7.3f}")


def regenerate_bayes():
    """Recreate the independent 96-series validation sample using the original generator."""
    import sys

    sys.path.insert(0, str(HERE / "scripts"))
    import numpy as np
    from toy_ar1 import bayes_forecast, sample

    positions = [128, 512, 1024, 2048]
    a, y = sample(96, 2049, 31337)
    reference = read_result("su/base_s1.json")
    forecasts = bayes_forecast(a, y, positions)
    for position in positions:
        mse = float(np.mean((forecasts[position] - a*y[:, position])**2))
        if not math.isclose(mse, reference[str(position)]["bayes"], rel_tol=1e-11, abs_tol=1e-14):
            raise ValueError(f"Regenerated Bayes MSE differs at history {position}")
    print("\nThe regenerated 96-series Bayes MSE matches at all four histories.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-bayes", action="store_true", help="Regenerate the toy Bayes scores with NumPy, SciPy, and PyTorch installed.")
    args = parser.parse_args()
    verify()
    if args.check_bayes:
        regenerate_bayes()
