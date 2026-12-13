"""Factorial packet test at fixed history length and matched posterior mean."""
import numpy as np

from ar1_packet_inputs import BRANCHES, PACKET, build_inputs as build_packet_inputs
from ar1_prefix_twin_inputs import _array_hash, sums
from forecast_bayes_targets import posterior_mean


PREFIX = 8192
RECENT = 512
TAPER = 32
SCALES = {"low": 0.8, "high": 1.2}
LEVELS = tuple(SCALES)


def _matched_history(base, scale, target, bound, noise, *, fixed_tilt=None):
    """Scale old observations and match the bounded-prior mean using one lag tilt.

    Moment sums for y(t) + c*h(t) are quadratic in c, so the scalar root
    can be solved using only six scalars per row after a single pass.
    """
    weight = np.clip((PREFIX - RECENT - np.arange(PREFIX + 1)) / TAPER, 0., 1.)
    path = base * (1. + (scale - 1.) * weight)
    lag = np.zeros_like(base)
    lag[:, 1:] = base[:, :-1] - target[:, None] * base[:, 1:]
    lag *= weight
    if fixed_tilt is not None:
        # Replaying a frozen intervention uses its archived coefficient directly.
        return (path + fixed_tilt[:, None] * lag).astype(np.float32), fixed_tilt
    xx0, xy0 = sums(path)
    xx2, xy2 = sums(lag)
    xx1 = 2. * np.sum(path[:, :-1] * lag[:, :-1], axis=1)
    xy1 = np.sum(path[:, :-1]*lag[:, 1:] + path[:, 1:]*lag[:, :-1], axis=1)

    def mean(c):
        xx = xx0 + c * (xx1 + c * xx2)
        xy = xy0 + c * (xy1 + c * xy2)
        return posterior_mean(xx, xy, bound, noise)

    lo, hi = np.full(len(base), -.125), np.full(len(base), .125)
    if np.any(mean(lo) >= target) or np.any(mean(hi) <= target):
        raise ValueError("Posterior match falls outside the prespecified lag-tilt range")
    for _ in range(42):
        mid = (lo + hi) / 2
        below = mean(mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    # Fixed, much finer than FP32 input precision; prevents machine-specific
    # last FP64 bits in the root search from changing model-visible paths.
    coeff = np.round(.5 * (lo + hi) * 2**30) / 2**30
    return (path + coeff[:, None] * lag).astype(np.float32), coeff


def build_inputs(protocol, reference, *, packet_inputs=None):
    old, original_meta = build_packet_inputs(protocol, reference) if packet_inputs is None else packet_inputs
    natural = old["paths"][PREFIX]
    old_hashes = original_meta["inputs_sha256"][str(PREFIX)]
    del old
    n = protocol["series_count"]
    bound = protocol["data"]["bound"]
    noise = protocol["data"]["noise_std"]
    end = PREFIX + PACKET + 1
    paths = {level: {branch: np.empty((n, end), np.float32) for branch in BRANCHES} for level in LEVELS}
    forecasts = {level: {branch: np.empty(n) for branch in BRANCHES} for level in LEVELS}
    sxx, center, correction, rms = [np.empty((n, 2)) for _ in range(4)]
    target = np.empty(n)
    query = natural["original"][:, end - 1].copy()
    for start in range(0, n, 32):
        rows = slice(start, min(start + 32, n))
        canonical = natural["original"][rows, :PREFIX + 1].astype(np.float64)
        target[rows] = posterior_mean(*sums(canonical), bound, noise)
        for j, level in enumerate(LEVELS):
            mod, correction[rows, j] = _matched_history(canonical, SCALES[level], target[rows], bound, noise)
            measured = mod.astype(np.float64)
            xx, xy = sums(measured)
            sxx[rows, j] = xx
            center[rows, j] = posterior_mean(xx, xy, bound, noise)
            # Describes the scale of old innovations under the original latent
            # coefficient. The latent coefficient is never passed to a predictor.
            a = reference["theta"][rows, None]
            residual = measured[:, 1:PREFIX - RECENT - TAPER] - a * measured[:, :PREFIX - RECENT - TAPER - 1]
            rms[rows, j] = np.sqrt(np.mean(residual**2, axis=1))
            np.testing.assert_array_equal(mod[:, PREFIX - RECENT:], canonical[:, PREFIX - RECENT:])
            for branch in BRANCHES:
                p = paths[level][branch][rows]
                p[:, :PREFIX + 1] = mod
                p[:, PREFIX + 1:] = natural[branch][rows, PREFIX + 1:end]
                np.testing.assert_array_equal(p[:, PREFIX - RECENT:], natural[branch][rows, PREFIX - RECENT:end])
                before, after = sums(p[:, PREFIX:].astype(np.float64))
                forecasts[level][branch][rows] = query[rows] * posterior_mean(xx + before, xy + after, bound, noise)

    difference = center[:, 1] - center[:, 0]
    if np.max(np.abs(center - target[:, None])) >= 1e-7 or np.max(np.abs(difference)) >= 1e-7:
        raise ValueError("Model-visible prefix posterior means do not match")
    ratio = sxx[:, 1] / sxx[:, 0]
    if not np.all(ratio > 1.5):
        raise ValueError("High and low precision overlap within an anchor")
    bayes_delta = np.stack([forecasts[k]["alternative"] - forecasts[k]["original"] for k in LEVELS], axis=1)
    bayes_rms = np.sqrt(np.mean(bayes_delta**2, axis=0))
    if not 0 < bayes_rms[1] / bayes_rms[0] < .8:
        raise ValueError("Expected Bayes packet movement to shrink at high precision")
    meta = dict(protocol_id=protocol["protocol_id"], series_count=n, prefix_length=PREFIX,
                packet_length=PACKET, common_recent_transitions=RECENT, taper_transitions=TAPER,
                levels=list(LEVELS), amplitude_scales=SCALES, original_packet_inputs_sha256=old_hashes,
                reference_array_sha256=original_meta["reference_array_sha256"],
                canonical_verified_histories=original_meta["canonical_verified_histories"],
                packet_sha256={k: _array_hash(natural[k][:, PREFIX:end]) for k in BRANCHES},
                inputs_sha256={k: {b: _array_hash(p) for b, p in branch.items()} for k, branch in paths.items()},
                max_abs_prefix_mean_difference=float(np.max(np.abs(difference))),
                rms_prefix_mean_difference=float(np.sqrt(np.mean(difference**2))),
                max_abs_prefix_mean_deviation_from_canonical=float(np.max(np.abs(center-target[:, None]))),
                max_abs_lag_tilt=float(np.max(np.abs(correction))),
                high_low_sxx_ratio_quantiles=np.quantile(ratio,[0,.05,.5,.95,1]).tolist(),
                old_innovation_rms_medians=np.median(rms, axis=0).tolist(),
                bayes_packet_rms=bayes_rms.tolist(), bayes_high_low_rms_ratio=float(bayes_rms[1]/bayes_rms[0]))
    return (dict(paths=paths, bayes=forecasts, series_id=np.arange(n), prefix_sxx=sxx,
                 prefix_posterior_mean=center, posterior_mean_canonical=target, query=query,
                 lag_tilt=correction, old_innovation_rms=rms), meta)
