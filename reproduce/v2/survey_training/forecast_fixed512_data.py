"""Batch-independent stream of fresh AR(1) series at a fixed context length."""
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
        assert count in (8, 16, 32, 64, 128, 256, 512)
        chunks = []
        remaining = count
        while remaining:
            block_id, offset = divmod(self.series_consumed, self.block_size)
            if self.block_id != block_id:
                self.block = sample_streams(self.seed + block_id, self.block_size,
                                            self.length, self.bound, self.noise_std)
                self.block_id = block_id
            take = min(remaining, self.block_size-offset)
            chunks.append({k:v[offset:offset+take] for k,v in self.block.items()})
            self.series_consumed += take
            remaining -= take
        data = {k:np.concatenate([chunk[k] for chunk in chunks],axis=0)
                if len(chunks)>1 else chunks[0][k] for k in chunks[0]}
        self.digest.update(np.ascontiguousarray(data['values']).tobytes())
        return data
