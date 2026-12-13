"""Canonical AR(1) histories and conditional or posterior-invariant old prefixes."""
import hashlib

import numpy as np
from scipy.signal import lfilter
from scipy.stats import truncnorm

from forecast_bayes_targets import posterior_mean


def sums(values):
    x, y = values[..., :-1], values[..., 1:]
    return np.sum(x * x, axis=-1), np.sum(x * y, axis=-1)


def variance(a, time, noise_std):
    return noise_std**2 * (1 - np.power(a, 2 * time)) / (1 - a * a)


def sample_suffix_coefficient(rng, suffix, cut, bound=.95, noise_std=.5):
    """Sample a|suffix. The first visible observation is at time cut > 0."""
    if cut < 1 or suffix.ndim != 2 or suffix.shape[1] < 2 or not (0 < bound < 1 and noise_std > 0):
        raise ValueError("Expected a suffix batch with >=1 transition and a stable AR prior")
    sxx, sxy = sums(suffix.astype(np.float64))
    boundary_sq = np.square(suffix[:, 0], dtype=np.float64)
    # Max of Gaussian boundary density over feasible variances, attained at
    # variance closest to boundary_sq. This tightens the rejection envelope.
    best_var = np.clip(boundary_sq, noise_std**2, variance(bound, cut, noise_std))
    draws = np.empty(len(suffix))
    pending = np.arange(len(suffix))
    while pending.size:
        x = sxx[pending]
        informed = x > 0
        proposal = rng.uniform(-bound, bound, len(pending))
        if np.any(informed):
            center = sxy[pending[informed]] / x[informed]
            scale = noise_std / np.sqrt(x[informed])
            proposal[informed] = truncnorm.rvs((-bound-center)/scale, (bound-center)/scale,
                                               loc=center, scale=scale, random_state=rng)
        v = variance(proposal, cut, noise_std)
        optimum = best_var[pending]
        log_accept = -.5 * (np.log(v / optimum) + boundary_sq[pending] * (1/v - 1/optimum))
        accept = np.log(rng.random(len(pending))) < log_accept
        draws[pending[accept]] = proposal[accept]
        pending = pending[~accept]
    return draws


def forward_path(rng, a, steps, noise_std):
    innovations = rng.normal(0, noise_std, steps)
    return np.r_[0., lfilter([1.], [1., -a], innovations)]


def conditional_twin(rng, suffix, cut, bound=.95, noise_std=.5):
    """Each history starts at zero; only the common suffix enters the sampler."""
    suffix = np.asarray(suffix, dtype=np.float64)
    coefficients = sample_suffix_coefficient(rng, suffix, cut, bound, noise_std)
    twin = np.empty((len(suffix), cut + suffix.shape[1]))
    times = np.arange(cut)
    for row, a in enumerate(coefficients):
        # Gaussian conditioning: add Cov(z_j,z_cut)/Var(z_cut) times the
        # endpoint residual to an unconditional AR draw z. This simulates
        # the exact bridge to suffix[row, 0] given the sampled coefficient.
        z = forward_path(rng, a, cut, noise_std)
        gain = np.power(a, cut-times) * variance(a, times, noise_std) / variance(a, cut, noise_std)
        twin[row, :cut] = z[:-1] + gain * (suffix[row, 0] - z[-1])
    twin[:, cut:] = suffix
    return twin, coefficients


def invariant_twin(rng, path, cut, blocks=8):
    """Reflect equal-sized old block interiors while fixing every temporal join."""
    if cut < blocks or cut >= len(path) or cut % blocks or blocks < 4:
        raise ValueError("The old prefix must divide into >=4 equal blocks")
    width = cut // blocks
    boundary = np.asarray(path[:cut+1:width], dtype=np.float64)
    basis, singular, _ = np.linalg.svd(np.stack((boundary[:-1], boundary[1:]), 1), full_matrices=False)
    basis = basis[:, singular > np.finfo(float).eps * blocks * singular.max()]
    v = rng.normal(size=blocks)
    v -= basis @ (basis.T @ v)
    v /= np.linalg.norm(v)
    twin = np.array(path, dtype=np.float64, copy=True)
    interiors = twin[:cut].reshape(blocks, width)[:, 1:]
    projection = np.sum(v[:, None] * interiors, axis=0)
    interiors -= 2 * v[:, None] * projection[None, :]
    return twin


def _array_hash(values):
    return hashlib.sha256(memoryview(np.ascontiguousarray(values)).cast('B')).hexdigest()


def _canonical_anchors(protocol, reference, history, *, complete_stream_hash=False):
    """Stream all canonical transitions, retaining only the needed prefix on the host."""
    histories = protocol['histories']
    count = protocol['series_count']
    bound = protocol['data']['bound']
    noise_std = protocol['data']['noise_std']
    expected_hashes = protocol['reference_array_sha256']
    verified_hashes = {name: _array_hash(reference[name]) for name in expected_hashes}
    if verified_hashes != expected_hashes:
        raise ValueError("Reference array hash disagrees with the canonical protocol")
    np.testing.assert_array_equal(reference['histories'], histories)
    if protocol['data']['initial_value'] != 0 or history not in histories:
        raise ValueError("The diagnostic requires the canonical zero start and an existing query")

    param_seed, noise_seed = np.random.SeedSequence(protocol['series_seed']).spawn(2)
    # Separate the affine operations to match the x86 implementation of uniform
    # on ARM hosts whose NumPy uniform kernel otherwise uses a fused operation.
    theta = np.random.default_rng(param_seed).random(count) * (2 * bound) - bound
    np.testing.assert_array_equal(theta, reference['theta'])
    rng = np.random.default_rng(noise_seed)
    observed = np.empty((count, history + 1), order='F', dtype=np.float64)
    observed[:, 0] = 0
    current = np.zeros(count)
    xx, xy = np.zeros(count), np.zeros(count)
    max_bayes_delta = 0.
    # The RNG draws in [time, canonical series ID] order even for unused times.
    begin = 0
    for j, stop in enumerate(histories):
        for start in range(begin, stop, 256):
            block = rng.normal(scale=noise_std, size=(min(stop-start, 256), count))
            for t, noise in enumerate(block, start + 1):
                nxt = theta * current + noise
                xx += current * current
                xy += current * nxt
                if t <= history:
                    observed[:, t] = nxt
                current = nxt
        np.testing.assert_array_equal(current, reference['query'][:, j])
        np.testing.assert_array_equal(current * theta, reference['oracle'][:, j])
        bayes = current * posterior_mean(xx, xy, bound=bound, noise_std=noise_std)
        max_bayes_delta = max(max_bayes_delta, float(np.max(np.abs(bayes-reference['bayes'][:, j]))))
        begin = stop
    if max_bayes_delta > 1e-12:
        raise ValueError("Regenerated Bayesian forecasts disagree with the archived references")
    meta = dict(reference_array_sha256=verified_hashes, canonical_max_bayes_delta=max_bayes_delta,
                canonical_verified_histories=histories)
    if complete_stream_hash:
        if history != max(histories):
            raise ValueError("Full stream digest requires retaining every history")
        # Historical storage also contains the next, unobserved target. Include
        # it in the archival hash without making it available to the evaluator.
        target = theta * current + rng.normal(scale=noise_std, size=count)
        digest = hashlib.sha256()
        for start in range(0, count, 16):
            rows = slice(start, min(start+16, count))
            block = np.ascontiguousarray(np.column_stack((observed[rows], target[rows])))
            digest.update(memoryview(block).cast("B"))
        meta["stream_sha256"] = digest.hexdigest()
    return observed, meta


def build_inputs(protocol, reference, *, history=16384, window=512, twin_seed=93612062):
    """Build paired 16k histories for all canonical IDs, sharing y[t-window:t+1].

    original, informative and invariant are [series, time] float32 arrays ready
    for adjacent-transition tokenization. Bayesian forecasts and latent
    coefficients use float64. The suffix includes both ends of all W transitions.
    """
    cut = history - window
    if window < 1 or cut < 8 or cut % 8:
        raise ValueError("The old prefix must divide into eight equal nonempty blocks")
    observed, metadata = _canonical_anchors(protocol, reference, history)
    count = len(observed)
    bound = protocol['data']['bound']
    noise_std = protocol['data']['noise_std']
    j = protocol['histories'].index(history)
    arrays = dict(series_id=np.arange(count, dtype=np.int64),
                  original=np.array(observed, order='C', dtype=np.float32),
                  informative=np.empty((count, history+1), dtype=np.float32),
                  invariant=np.empty((count, history+1), dtype=np.float32),
                  theta_original=reference['theta'].copy(),
                  theta_informative=np.empty(count),
                  query=reference['query'][:, j].copy(),
                  oracle_original=reference['oracle'][:, j].copy(),
                  bayes_original=reference['bayes'][:, j].copy(),
                  bayes_informative=np.empty(count), bayes_invariant=np.empty(count),
                  informative_prefix_rms=np.empty(count), invariant_prefix_rms=np.empty(count))
    right, null = [np.random.default_rng(s) for s in np.random.SeedSequence(twin_seed).spawn(2)]
    max_stat = np.zeros(2)
    max_null_fp32 = 0.
    for lo in range(0, count, 16):
        rows = slice(lo, min(lo+16, count))
        base = np.ascontiguousarray(observed[rows])
        suffix = base[:, cut:]
        alt, theta = conditional_twin(right, suffix, cut, bound, noise_std)
        unchanged = np.stack([invariant_twin(null, path, cut) for path in base])
        np.testing.assert_array_equal(alt[:, cut:], suffix)
        np.testing.assert_array_equal(unchanged[:, cut:], suffix)
        if not (np.isfinite(alt).all() and np.isfinite(unchanged).all()
                and np.all(alt[:, 0] == 0) and np.all(unchanged[:, 0] == 0)):
            raise ValueError("Invalid twin input")
        arrays['informative'][rows] = alt
        arrays['invariant'][rows] = unchanged
        arrays['theta_informative'][rows] = theta
        x, z = sums(base)
        u, v = sums(unchanged)
        max_stat = np.maximum(max_stat, [np.max(np.abs(x-u)), np.max(np.abs(z-v))])
        for name, values in [('informative', alt), ('invariant', unchanged)]:
            arrays['bayes_'+name][rows] = base[:, -1] * posterior_mean(
                *sums(values), bound=bound, noise_std=noise_std)
            arrays[name+'_prefix_rms'][rows] = np.sqrt(np.mean(
                (values[:, :cut]-base[:, :cut])**2, axis=1))
        base32 = arrays['original'][rows].astype(np.float64)
        unchanged32 = arrays['invariant'][rows].astype(np.float64)
        round_diff = base32[:, -1] * (posterior_mean(*sums(base32), bound, noise_std)
                                      - posterior_mean(*sums(unchanged32), bound, noise_std))
        max_null_fp32 = max(max_null_fp32, float(np.max(np.abs(round_diff))))

    bayes_delta = arrays['bayes_informative'] - arrays['bayes_original']
    null_delta = arrays['bayes_invariant'] - arrays['bayes_original']
    delta_rms = float(np.sqrt(np.mean(bayes_delta**2)))
    if np.max(np.abs(null_delta)) > 1e-12 or max_null_fp32 > 1e-6 or delta_rms <= 0:
        raise ValueError("Twin diagnostic reference check failed")
    arrays['oracle_informative'] = arrays['theta_informative'] * arrays['query']
    metadata.update(protocol_id=protocol['protocol_id'], series_count=count,
                    history=history, window=window, twin_seed=twin_seed,
                    diagnostic_batch_size=16, reflection_blocks=8,
                    informative_bayes_change_rms=delta_rms,
                    invariant_max_bayes_delta=float(np.max(np.abs(null_delta))),
                    invariant_max_bayes_delta_after_fp32_cast=max_null_fp32,
                    invariant_max_stat_delta=max_stat.tolist(),
                    informative_prefix_rms=float(np.sqrt(np.mean(arrays['informative_prefix_rms']**2))),
                    invariant_prefix_rms=float(np.sqrt(np.mean(arrays['invariant_prefix_rms']**2))),
                    inputs_sha256={name: _array_hash(arrays[name])
                                   for name in ('original', 'informative', 'invariant')})
    return arrays, metadata
