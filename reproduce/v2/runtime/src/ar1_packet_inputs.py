"""Paired, in-distribution 512-transition packets at short and long AR(1) histories."""
import numpy as np

from ar1_prefix_twin_inputs import _array_hash, _canonical_anchors, forward_path, sums, variance
from forecast_bayes_targets import posterior_mean


PREFIXES = (512, 8192)
PACKET = 512
LAGS = (0, 512, 2048, 8192)
PACKET_SEED = 93612063
BRANCHES = ("original", "alternative")


def _gain(a, steps, noise_std):
    """Coefficient of an endpoint displacement in the conditional bridge mean."""
    times = np.arange(steps + 1)
    return a**(steps - times) * variance(a, times, noise_std) / variance(a, steps, noise_std)


def _twin_packet(rng, a, packet, noise_std):
    times = np.arange(PACKET + 1)
    z = forward_path(rng, a, PACKET, noise_std) + packet[0] * a**times
    transformed = z + _gain(a, PACKET, noise_std) * (packet[-1] - z[-1])
    transformed[[0, -1]] = packet[[0, -1]]
    return transformed


def _short_prefix(a, segment, noise_std):
    """Map the interior bridge residual and the ending standard normal to the short path."""
    short, long = PREFIXES
    start, end = segment[0], segment[-1]
    # Compute sqrt(V_short/V_long)-1 without catastrophic cancellation.
    ratio_minus_one = (a**(2*long) - a**(2*short)) / (1 - a**(2*long))
    offset = end * ratio_minus_one / (1 + np.sqrt(1 + ratio_minus_one))
    powers = a**np.arange(short + 1)
    path = segment - powers * start + _gain(a, short, noise_std) * (offset + powers[-1] * start)
    path[0], path[-1] = 0., end + offset
    return path, offset


def build_inputs(protocol, reference, *, canonical_inputs=None, packet_seed=PACKET_SEED):
    """Return paths[prefix][branch] in FP32 and exact Bayes references in FP64.

    The long/original arm is the canonical path, with both packet boundaries and
    the subsequent observations held fixed under alternative packet draws. The
    two prefix lengths share the same packets and tail to input precision.
    """
    short, long = PREFIXES
    duration = PACKET + max(LAGS)
    max_query = long + duration
    retained = next(h for h in protocol["histories"] if h >= max_query)
    if canonical_inputs is None:
        canonical, meta = _canonical_anchors(protocol, reference, retained)
    else:
        canonical, canonical_metadata = canonical_inputs
        if canonical.shape[0] != protocol["series_count"] or canonical.shape[1] <= max_query:
            raise ValueError("Canonical paths do not cover the packet histories")
        meta = dict(canonical_metadata)
    a = reference["theta"].copy()
    n = len(a)
    bound, noise_std = protocol["data"]["bound"], protocol["data"]["noise_std"]
    rng = np.random.default_rng(packet_seed)
    paths = {p: {key: np.empty((n, p + duration + 1), np.float32) for key in BRANCHES} for p in PREFIXES}
    forecasts = {p: {key: np.empty((n, len(LAGS))) for key in BRANCHES} for p in PREFIXES}
    oracle = {p: np.empty((n, len(LAGS))) for p in PREFIXES}
    prefix_sxx, prefix_mean = {p: np.empty(n) for p in PREFIXES}, {p: np.empty(n) for p in PREFIXES}
    max_coupling_shift = 0.
    max_roundoff = 0.
    for lo in range(0, n, 32):
        rows = slice(lo, min(lo+32, n))
        original = np.ascontiguousarray(canonical[rows, :max_query+1])
        alt = original.copy()
        short_base = np.empty((len(original), short+duration+1))
        offsets = np.empty(len(original))
        for i, theta in enumerate(a[rows]):
            alt[i, long:long+PACKET+1] = _twin_packet(rng, theta, original[i, long:long+PACKET+1], noise_std)
            short_base[i, :short+1], offsets[i] = _short_prefix(theta, original[i, long-short:long+1], noise_std)
        max_coupling_shift = max(max_coupling_shift, float(np.max(np.abs(offsets))))
        # Future innovations are synchronized across prefix lengths, so the
        # real-arithmetic short-long offset propagates as a**j times offset.
        shift = offsets[:, None] * np.power(a[rows, None], np.arange(duration + 1))
        short_base[:, short:] = original[:, long:] + shift
        short_alt = short_base.copy()
        short_alt[:, short:short+PACKET+1] = alt[:, long:long+PACKET+1] + shift[:, :PACKET+1]
        for p, observed, changed in ((short, short_base, short_alt), (long, original, alt)):
            xx, xy = sums(observed[:, :p+1])
            prefix_sxx[p][rows] = xx
            prefix_mean[p][rows] = posterior_mean(xx, xy, bound, noise_std)
            query_ids = p + PACKET + np.asarray(LAGS)
            oracle[p][rows] = observed[:, query_ids] * a[rows, None]
            for key, full in (("original", observed), ("alternative", changed)):
                paths[p][key][rows] = full
                # Incremental sufficient sums over successive segments reproduce
                # the full-history posterior at each query using its own history.
                sxx, sxy = np.zeros(len(full)), np.zeros(len(full))
                xx32, xy32 = sxx.copy(), sxy.copy()
                start = 0
                for j, t in enumerate(query_ids):
                    sx, sy = sums(full[:, start:t+1])
                    sxx += sx
                    sxy += sy
                    forecasts[p][key][rows, j] = full[:, t] * posterior_mean(sxx, sxy, bound, noise_std)
                    model_path = paths[p][key][rows, start:t+1].astype(np.float64)
                    sx, sy = sums(model_path)
                    xx32 += sx
                    xy32 += sy
                    ref32 = model_path[:, -1] * posterior_mean(xx32, xy32, bound, noise_std)
                    max_roundoff = max(max_roundoff, float(np.max(np.abs(ref32 - forecasts[p][key][rows, j]))))
                    start = t
            assert np.all(paths[p]["original"][rows, 0] == 0)
            np.testing.assert_array_equal(paths[p]["original"][rows, :p+1], paths[p]["alternative"][rows, :p+1])
            np.testing.assert_array_equal(paths[p]["original"][rows, p+PACKET:], paths[p]["alternative"][rows, p+PACKET:])
        for key in BRANCHES:
            np.testing.assert_array_equal(paths[short][key][rows, short:], paths[long][key][rows, long:])

    del canonical
    for p in PREFIXES:
        assert all(np.isfinite(forecasts[p][key]).all() for key in BRANCHES)
    assert max_roundoff < 1e-6
    meta.update(protocol_id=protocol["protocol_id"], series_count=n, prefixes=list(PREFIXES), packet_length=PACKET,
                packet_seed=packet_seed, lags=list(LAGS), max_boundary_coupling_shift=max_coupling_shift,
                max_bayes_change_due_to_fp32_inputs=max_roundoff, forecast_sign="alternative minus original",
                inputs_sha256={str(p): {k: _array_hash(v) for k, v in paths[p].items()} for p in PREFIXES},
                bayes_response_rms={str(p): np.sqrt(np.mean((forecasts[p]["alternative"] -
                                         forecasts[p]["original"])**2, axis=0)).tolist() for p in PREFIXES},
                prefix_posterior_mean_difference_rms=float(np.sqrt(np.mean((prefix_mean[long]-prefix_mean[short])**2))),
                prefix_sxx_median={str(p): float(np.median(prefix_sxx[p])) for p in PREFIXES})
    data = dict(paths=paths, bayes=forecasts, oracle=oracle, theta=a, prefix_sxx=prefix_sxx,
                prefix_posterior_mean=prefix_mean, series_id=np.arange(n, dtype=np.int64))
    return data, meta
