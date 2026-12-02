"""Batch-independent stream of fresh AR(1) series for the fixed-512 sweep."""
import hashlib
import numpy as np
from forecast_data import sample_streams

class FixedTrainingStream:
    block_size = 256

    def __init__(self, seed, length=512, bound=.95, noise_std=.5):
        self.seed, self.length, self.bound, self.noise_std = seed, length, bound, noise_std
        self.block_id = None
        self.block = None
        self.series_consumed = 0
        self.digest = hashlib.sha256()

    def batch(self, count):
        assert count in (16, 64, 256)
        start = self.series_consumed
        block_id, offset = divmod(start, self.block_size)
        assert offset + count <= self.block_size
        if self.block_id != block_id:
            self.block = sample_streams(self.seed + block_id, self.block_size,
                                        self.length, self.bound, self.noise_std)
            self.block_id = block_id
        values = self.block['values'][offset:offset+count]
        theta = self.block['theta'][offset:offset+count]
        self.digest.update(np.ascontiguousarray(values).tobytes())
        self.series_consumed += count
        return {'values': values, 'theta': theta}
