"""Shared paths and Bayes targets for the four final-layer gate calibration conditions.

At transition t, model input is (y[t-1], y[t]) and the target forecast is y[t+1].
The strong/weak counterfactuals change only an early prefix. Both packet branches
share the entire following tail. The ordinary cohort is unmodified.
"""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

import numpy as np

from ar1_packet_inputs import BRANCHES, PACKET, _twin_packet
from ar1_precision_inputs import LEVELS, PREFIX, SCALES, _matched_history
from ar1_prefix_twin_inputs import _array_hash, _canonical_anchors, forward_path, sums
from forecast_bayes_targets import posterior_mean

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'config/evaluation/ar1_comparison_v1.json'
PACKET_ARCHIVE = ROOT / 'results/2026-12-06-ar1-evidence-packet'
PRECISION_ARCHIVE = ROOT / 'results/2026-12-06-ar1-equal-length-precision'
ARCHIVED_CACHE = Path('/tmp/project182-overnight-gate-inputs-v1')
CACHE = Path('/tmp/project182-gate-rescue-data-v1')
FIT_SEED = 93120743
PACKET_TIMES = (PREFIX + PACKET, PREFIX + PACKET + 8192)
HISTORIES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
ALL_LEVELS = (*LEVELS, 'natural')


def bayes_at(y, times):
    """Bayes forecast at each requested time; each prefix includes its last transition."""
    y = np.asarray(y)
    times = tuple(int(t) for t in times)
    if y.ndim != 2 or not times or min(times) < 0 or max(times) >= y.shape[1]:
        raise ValueError('Invalid history endpoints')
    prev = 0
    xx = np.zeros(len(y))
    xy = np.zeros(len(y))
    table = {}
    for end in sorted(set(times)):
        block = np.asarray(y[:, prev:end + 1], dtype=np.float64)
        bx, by = sums(block)
        xx += bx
        xy += by
        table[end] = y[:, end] * posterior_mean(xx, xy)
        prev = end
    return np.column_stack([table[t] for t in times])


def _new_fit(count):
    # Independent of the canonical sampler seed and of the packet bridge draws.
    param_seed, obs_seed, alternate_seed = np.random.SeedSequence(FIT_SEED).spawn(3)
    theta = np.random.default_rng(param_seed).uniform(-.95, .95, count)
    rng = np.random.default_rng(obs_seed)
    paths = np.stack([forward_path(rng, a, HISTORIES[-1], .5) for a in theta])
    ref = dict(theta=theta, histories=np.array(HISTORIES),
               query=paths[:, HISTORIES], oracle=theta[:, None] * paths[:, HISTORIES],
               bayes=bayes_at(paths, HISTORIES))
    return paths, ref, np.random.default_rng(alternate_seed)


def _packet_donor_arrays(canonical, theta, rng, *, frozen_prefix=None):
    count = len(theta)
    end = PACKET_TIMES[0]
    alternative = np.stack([_twin_packet(rng, a, canonical[i, PREFIX:end + 1], .5)
                            for i, a in enumerate(theta)]).astype('float32')
    natural_prefix = canonical[:, :PREFIX + 1].astype('float32').astype('float64')
    target = (posterior_mean(*sums(natural_prefix)) if frozen_prefix is None
              else frozen_prefix['posterior_mean_canonical'])
    prefixes = {level: np.empty((count, PREFIX + 1), dtype='float32') for level in LEVELS}
    for start in range(0, count, 32):
        rows = slice(start, start + 32)
        for j, level in enumerate(LEVELS):
            tilt = None if frozen_prefix is None else frozen_prefix['lag_tilt'][rows, j]
            prefixes[level][rows], _ = _matched_history(natural_prefix[rows], SCALES[level],
                                                         target[rows], .95, .5, fixed_tilt=tilt)
    return alternative, prefixes


def _build(directory, split, count):
    protocol = json.loads(PROTOCOL.read_text())
    if split == 'eval':
        with np.load(ROOT / protocol['reference_source']) as archive:
            ref = {k: archive[k] for k in protocol['reference_array_sha256']}
        canonical, meta = _canonical_anchors(protocol, ref, HISTORIES[-1])
        pk_meta = json.loads((PACKET_ARCHIVE/'cpu_inputs.json').read_text())
        prec_meta = json.loads((PRECISION_ARCHIVE/'cpu_inputs.json').read_text())
        if ARCHIVED_CACHE.joinpath('precision_high_original.npy').exists():
            def verified(name, sha):
                value = np.load(ARCHIVED_CACHE / (name + '.npy'), mmap_mode='r')
                if _array_hash(value) != sha:
                    raise ValueError(f'Invalid archived path contents: {name}')
                return value
            ends = slice(PREFIX, PACKET_TIMES[0] + 1)
            pk = {b: verified(f'packet_{PREFIX}_{b}', pk_meta['inputs_sha256'][str(PREFIX)][b])
                  for b in BRANCHES}
            alternative = np.array(pk['alternative'][:, ends])
            prefixes = {}
            for level in LEVELS:
                for branch in BRANCHES:
                    path = verified(f'precision_{level}_{branch}', prec_meta['inputs_sha256'][level][branch])
                    np.testing.assert_array_equal(path[:, ends], pk[branch][:, ends])
                    if branch == 'original':
                        prefixes[level] = np.array(path[:, :PREFIX+1])
                    else:
                        np.testing.assert_array_equal(prefixes[level], path[:, :PREFIX+1])
            # Native long/original is the canonical stream, including the full delay.
            for start in range(0, count, 32):
                rows = slice(start, start + 32)
                np.testing.assert_array_equal(canonical[rows, :PACKET_TIMES[-1]+1].astype('float32'),
                                              pk['original'][rows])
                np.testing.assert_array_equal(pk['alternative'][rows, PACKET_TIMES[0]:],
                                              pk['original'][rows, PACKET_TIMES[0]:])
        else:
            # Solving the lag tilt again can change a float32 prefix by one ULP
            # across BLAS builds. The archived interventions include all tilts.
            with np.load(PRECISION_ARCHIVE/'cpu_references.npz') as locked:
                np.testing.assert_array_equal(locked['levels'], LEVELS)
                frozen_prefix = {k: locked[k] for k in ('posterior_mean_canonical', 'lag_tilt')}
            alternative, prefixes = _packet_donor_arrays(canonical, ref['theta'],
                                                         np.random.default_rng(pk_meta['packet_seed']),
                                                         frozen_prefix=frozen_prefix)
    else:
        canonical, ref, rng = _new_fit(count)
        alternative, prefixes = _packet_donor_arrays(canonical, ref['theta'], rng)
        meta = dict(series_seed=FIT_SEED, sampler='independent stable AR(1), Gaussian innovations')
    # C order gives contiguous rows for streaming model evaluation.
    ordinary = np.ascontiguousarray(canonical, dtype='float32')
    del canonical
    np.save(directory/'ordinary.npy', ordinary)
    np.save(directory/'alternative.npy', alternative)
    np.savez(directory/'ordinary_reference.npz', **ref)
    for level in LEVELS:
        np.save(directory/(level + '_prefix.npy'), prefixes[level])
    responses = np.empty((count, len(ALL_LEVELS), len(BRANCHES), len(PACKET_TIMES)))
    for start in range(0, count, 32):
        rows = slice(start, start + 32)
        for j, level in enumerate(ALL_LEVELS):
            y = ordinary[rows, :PACKET_TIMES[-1] + 1].copy()
            if level in LEVELS:
                y[:, :PREFIX + 1] = prefixes[level][rows]
                np.testing.assert_array_equal(y[:, PREFIX-512:], ordinary[rows, PREFIX-512:PACKET_TIMES[-1]+1])
            for k, branch in enumerate(BRANCHES):
                if branch == 'alternative':
                    np.testing.assert_array_equal(y[:, [PREFIX, PACKET_TIMES[0]]], alternative[rows][:, [0,-1]])
                    y[:, PREFIX:PACKET_TIMES[0]+1] = alternative[rows]
                responses[rows, j, k] = bayes_at(y, PACKET_TIMES)
    np.save(directory/'packet_reference.npy', responses)
    if split == 'eval':
        with np.load(PRECISION_ARCHIVE/'cpu_references.npz') as archived:
            for k, branch in enumerate(BRANCHES):
                np.testing.assert_allclose(responses[:, :2, k, 0], archived['bayes_'+branch], atol=1e-12, rtol=0)
        # Check the assembled paths themselves against archived fingerprints, including fallback regeneration.
        for branch in BRANCHES:
            y = ordinary[:, :PACKET_TIMES[-1] + 1].copy()
            if branch == 'alternative':
                y[:, PREFIX:PACKET_TIMES[0]+1] = alternative
            if _array_hash(y) != pk_meta['inputs_sha256'][str(PREFIX)][branch]:
                raise ValueError('Assembled natural packet differs from archived cohort')
            y = y[:, :PACKET_TIMES[0]+1].copy()
            for level in LEVELS:
                y[:, :PREFIX + 1] = prefixes[level]
                if _array_hash(y) != prec_meta['inputs_sha256'][level][branch]:
                    raise ValueError('Assembled precision packet differs from archived cohort')
        meta['packet_inputs_sha256'] = pk_meta['inputs_sha256'][str(PREFIX)]
        meta['precision_inputs_through_arrival_sha256'] = prec_meta['inputs_sha256']
    meta.update(split=split, count=count, ordinary_histories=HISTORIES, levels=ALL_LEVELS,
                branches=BRANCHES, packet_times=PACKET_TIMES,
                ordinary_fp32_sha256=_array_hash(ordinary),
                alternative_block_sha256=_array_hash(alternative),
                prefix_sha256={k: _array_hash(a) for k, a in prefixes.items()},
                packet_references_sha256=_array_hash(responses),
                ordinary_reference_sha256={k: _array_hash(a) for k, a in ref.items()})
    tmp = directory/'manifest.new'
    tmp.write_text(json.dumps(meta, indent=2) + '\n')
    tmp.replace(directory/'manifest.json')


class GateRescueData:
    """Memory-mapped split. Same IDs, packet boundaries and rows for every model/arm."""
    def __init__(self, split, fit_count=160, cache_dir=None):
        if split not in ('fit', 'eval'):
            raise ValueError(f'Unknown split {split}')
        self.n = int(fit_count) if split == 'fit' else 2048
        if self.n <= 0:
            raise ValueError('Empty split')
        self.directory = Path(cache_dir or CACHE) / (f'fit_{FIT_SEED}_{self.n}' if split == 'fit' else 'canonical')
        d = self.directory
        d.mkdir(parents=True, exist_ok=True)
        with (d/'.build.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not (d/'manifest.json').exists():
                _build(d, split, self.n)
        self.metadata = json.loads((d/'manifest.json').read_text())
        self.histories = HISTORIES
        self.levels = ALL_LEVELS
        self.branches = BRANCHES
        self.observed = np.load(d/'ordinary.npy', mmap_mode='r')
        self.alternative = np.load(d/'alternative.npy', mmap_mode='r')
        self.prefixes = {k: np.load(d/(k+'_prefix.npy'), mmap_mode='r') for k in LEVELS}
        self.references = np.load(d/'packet_reference.npy', mmap_mode='r')
        with np.load(d/'ordinary_reference.npz') as ref:
            self.ordinary_reference = {name: ref[name] for name in ref.files}
        actual = {k: _array_hash(a) for k, a in self.ordinary_reference.items()}
        if split == 'eval' and actual != json.loads(PROTOCOL.read_text())['reference_array_sha256']:
            raise ValueError('Cached canonical reference hashes disagree with protocol')
        if self.observed.shape != (self.n, HISTORIES[-1]+1) or self.metadata['count'] != self.n:
            raise ValueError('Unexpected observation cache shape')

    def packet(self, ids, level, branch):
        if level not in ALL_LEVELS or branch not in BRANCHES:
            raise ValueError('Invalid packet branch or evidence level')
        y = self.observed[ids, :PACKET_TIMES[-1]+1].copy()
        if level != 'natural':
            y[..., :PREFIX+1] = self.prefixes[level][ids]
        if branch == 'alternative':
            y[..., PREFIX:PACKET_TIMES[0]+1] = self.alternative[ids]
        return y

    def packet_targets(self, ids, level, branch):
        return self.references[ids, ALL_LEVELS.index(level), BRANCHES.index(branch)]

    def ordinary(self, ids, max_history=HISTORIES[-1]):
        if not 0 < max_history <= HISTORIES[-1]:
            raise ValueError('Invalid ordinary history')
        return self.observed[ids, :max_history+1]

    def ordinary_targets(self, ids):
        return {k: self.ordinary_reference[k][ids] for k in ('theta', 'bayes', 'oracle', 'query')}
