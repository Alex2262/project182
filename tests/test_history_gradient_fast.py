"""CPU checks for boundary semantics, independent of the CUDA implementation."""
import sys
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from forecast_history_gradient_fast import boundary_convolution, segmented_core


class BoundaryTests(unittest.TestCase):
    def test_convolution_outputs_and_gradients(self):
        torch.manual_seed(31)
        for arm in ('full', 'detach', 'reset'):
            x = torch.randn(2, 32, 5, dtype=torch.float64, requires_grad=True)
            w = torch.randn(5, 1, 4, dtype=torch.float64, requires_grad=True)
            cache = x.new_zeros(2, 3, 5); ys = []
            for lo in range(0, 32, 8):
                if arm == 'reset': cache = torch.zeros_like(cache)
                if arm == 'detach': cache = cache.detach()
                joined = torch.cat((cache, x[:, lo:lo+8]), dim=1)
                ys.append(F.silu(F.conv1d(joined.transpose(1, 2), w, groups=5).transpose(1, 2)))
                cache = joined[:, -3:]
            expected = torch.cat(ys, dim=1)
            actual = boundary_convolution(x, w, None, arm, 8)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            expected_grad = torch.autograd.grad(expected.square().sum(), (x, w), retain_graph=True)
            actual_grad = torch.autograd.grad(actual.square().sum(), (x, w))
            for a, e in zip(actual_grad, expected_grad):
                torch.testing.assert_close(a, e, atol=1e-11, rtol=1e-11)

    def test_batched_convolution_cache(self):
        torch.manual_seed(32)
        for arm in ('full', 'detach', 'reset'):
            x = torch.randn(2, 32, 5, dtype=torch.float64, requires_grad=True)
            w = torch.randn(5, 1, 4, dtype=torch.float64, requires_grad=True)
            def native(x, cache=None, output_final_state=False):
                prefix = x.new_zeros(x.shape[0], 3, 5) if cache is None else cache[:, :, -3:].transpose(1, 2)
                joined = torch.cat((prefix, x), 1)
                return F.silu(F.conv1d(joined.transpose(1, 2), w, groups=5).transpose(1, 2)), None
            expected = boundary_convolution(x, w, None, arm, 8)
            actual = boundary_convolution(x, w, None, arm, 8, native=native)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            eg = torch.autograd.grad(expected.square().sum(), (x, w), retain_graph=True)
            ag = torch.autograd.grad(actual.square().sum(), (x, w))
            for a, e in zip(ag, eg): torch.testing.assert_close(a, e, atol=1e-11, rtol=1e-11)

    def test_recurrence_outputs_and_gradients(self):
        def recurrence(q, k, v, g, beta, initial_state=None, output_final_state=False,
                       boundary=None, arm='full'):
            state = q.new_zeros(q.shape[0], q.shape[2], v.shape[-1], k.shape[-1]) if initial_state is None else initial_state
            ys = []
            for t in range(q.shape[1]):
                if boundary and t % boundary == 0:
                    if arm == 'reset': state = torch.zeros_like(state)
                    if arm == 'detach': state = state.detach()
                state = torch.sigmoid(g[:, t])[..., None, None] * state
                error = v[:, t] - torch.einsum('bhvk,bhk->bhv', state, k[:, t])
                state = state + torch.sigmoid(beta[:, t])[..., None, None] * error.unsqueeze(-1) * k[:, t].unsqueeze(-2)
                ys.append(torch.einsum('bhvk,bhk->bhv', state, q[:, t]))
            return torch.stack(ys, 1), state if output_final_state else None
        torch.manual_seed(33)
        for arm in ('full', 'detach', 'reset'):
            xs = {n:torch.randn(shape, dtype=torch.float64, requires_grad=True)
                  for n, shape in [('q',(2,16,2,3)),('k',(2,16,2,3)),('v',(2,16,2,4)),('g',(2,16,2)),('beta',(2,16,2))]}
            actual, _ = segmented_core(recurrence, arm, 4, **xs)
            expected, _ = recurrence(**xs, boundary=4, arm=arm)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            eg = torch.autograd.grad(expected[:, -4:].square().sum(), tuple(xs.values()), retain_graph=True)
            ag = torch.autograd.grad(actual[:, -4:].square().sum(), tuple(xs.values()))
            for a, e in zip(ag, eg): torch.testing.assert_close(a, e, atol=1e-10, rtol=1e-10)
            prefix = sum(float(a[:, :-4].abs().sum()) for a in ag)
            self.assertGreater(prefix, 0) if arm == 'full' else self.assertEqual(prefix, 0)

if __name__ == '__main__': unittest.main()
