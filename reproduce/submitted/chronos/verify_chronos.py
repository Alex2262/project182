"""Check the archived zero-shot Chronos-Bolt aggregate without downloading a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path

RESULT = Path(__file__).with_name("chronos_results.json")
SHA256 = "5c2ab799d0b8864b0e9726028a5b5c1dfb67700b7214b47a5c66639655bb506f"
HISTORIES = (16, 32, 64, 128, 256, 512, 1024, 2048)


def replay_bayes():
    import numpy as np
    from chronos_ar1_tests import ar, bayes_next

    rng = np.random.default_rng(0)
    n = 512
    # The preceding precision experiment draws coefficients and 256 innovations.
    rng.uniform(-0.95, 0.95, n)
    rng.standard_normal((256, n))
    a = rng.uniform(-0.95, 0.95, n)
    series = ar(rng, a, 0.0, 2049)
    result = {}
    for t in HISTORIES:
        h = series[:, :t + 1]
        result[t] = float(np.mean((bayes_next(h) - a * h[:, -1]) ** 2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-bayes", action="store_true",
                        help="regenerate the 512 paths and all Bayes scores with NumPy and SciPy")
    args = parser.parse_args()
    reference = replay_bayes() if args.recompute_bayes else None
    data = RESULT.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Archived Chronos results checksum differs from the submission source")
    rows = json.loads(data)["error_vs_context"]
    replayed = json.loads(RESULT.with_name("chronos_results_replay.json").read_text())["error_vs_context"]
    if set(replayed) != set(rows):
        raise ValueError("Independent model replay covers different histories")
    if set(rows) != {str(t) for t in HISTORIES}:
        raise ValueError("Missing or unexpected history length")
    print("Transitions   Chronos MSE      Bayes MSE     Chronos/Bayes")
    for t in HISTORIES:
        model, bayes = rows[str(t)]["chronos"], rows[str(t)]["bayes"]
        if not all(math.isfinite(x) and x > 0 for x in (model, bayes)):
            raise ValueError(f"Invalid score at {t} transitions")
        rerun = replayed[str(t)]
        if abs(model - rerun["chronos"]) > 6e-9 or abs(bayes - rerun["bayes"]) > 1e-14:
            raise ValueError(f"Independent model replay differs at {t} transitions")
        if reference is not None and not math.isclose(bayes, reference[t], rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError(f"Recomputed Bayes score differs at {t} transitions")
        print(f"{t:11d}   {model:10.7f}    {bayes:10.7f}       {model/bayes:8.3f}")


if __name__ == "__main__":
    main()
