"""CPU regression checks against the original NumPy/cached evaluation loop."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from forecast_eval_stream import predict_batch, transition_tokens


class CachedPredictor(torch.nn.Module):
    def forward(self, tokens, states=None, return_state=False):
        # Nontrivial history dependence catches accidental resets between queries
        # or leakage from an earlier series batch.
        state = torch.zeros(len(tokens)) if states is None else states
        outputs = []
        for x in tokens.unbind(1):
            state = 0.93 * state + x[:, 0] * x[:, 1]
            outputs.append(state.clone())
        return torch.stack(outputs, 1), state


def legacy(model, values, histories, chunk):
    cache = None; last = 0; outputs = []
    for history in histories:
        while last < history:
            stop = min(history, last + chunk)
            tokens = torch.as_tensor(np.stack((values[:, last:stop], values[:, last+1:stop+1]), -1), dtype=torch.float32)
            pred, cache = model(tokens, states=cache, return_state=True)
            last = stop
        outputs.append(pred[:, -1].double().numpy())
    return np.stack(outputs, 1)


class StreamTests(unittest.TestCase):
    def test_original_predictions_for_multiple_batches_and_chunk_sizes(self):
        values = np.random.default_rng(185).normal(size=(11, 34))
        histories = [1, 4, 9, 16, 33]
        device_values = torch.from_numpy(values.astype(np.float32))
        for chunk in (1, 4, 10, 64):
            expected = legacy(CachedPredictor(), values, histories, chunk)
            for batch in (1, 4, 8, 16):
                actual = torch.cat([predict_batch(CachedPredictor(), device_values[i:i+batch], histories, chunk)
                                    for i in range(0, len(values), batch)]).double().numpy()
                np.testing.assert_array_equal(actual, expected)

    def test_tokens_cast_and_observation_overlap(self):
        values = np.random.default_rng(186).normal(size=(3, 20))
        actual = transition_tokens(torch.from_numpy(values.astype(np.float32)), 3, 14)
        expected = np.stack((values[:, 3:14], values[:, 4:15]), -1).astype(np.float32)
        np.testing.assert_array_equal(actual.numpy(), expected)
        torch.testing.assert_close(actual[:, :-1, 1], actual[:, 1:, 0], rtol=0, atol=0)

    def test_deadline_and_invalid_histories(self):
        values = torch.ones(3, 20)
        with self.assertRaises(TimeoutError):
            predict_batch(CachedPredictor(), values, [4, 8], 2, deadline=0)
        for hs in ([0], [4, 4], [8, 4], [20]):
            with self.assertRaises(ValueError):
                predict_batch(CachedPredictor(), values, hs, 2)


if __name__ == '__main__':
    unittest.main()
