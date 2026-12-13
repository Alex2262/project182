"""Same-memory and token-only controllers for the pinned Gated DeltaNet mixer.

A two-row projection C=US of the value-by-key memory is sufficient for all
five reads. Once its causal controller has produced the actual gates and keys,
the full native value-by-key update can consume them with its usual kernel.
"""
from functools import partial
from types import FunctionType, MethodType

import torch
from torch import nn
from torch.nn import functional as F

from forecast_reference import ReferenceForecaster


VALUE_RANK = 2
READ_ADDRESSES = 5
FEATURES = (READ_ADDRESSES + 1) * VALUE_RANK
CONTROLS = 3


def _work_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _unit(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _offsets(reads, uv, token, weights):
    # Five reads, then the predicted-value error at the incoming key. Preserve
    # separate nonlinearities so that the innovation is distinguishable from a
    # linear combination of the native read and current projected value.
    features = torch.cat((reads.flatten(-2), uv - reads[..., 0, :]), dim=-1)
    return torch.tanh(token + torch.einsum('...hf,hfo->...ho', features.tanh(), weights))


def _apply_offsets(raw_key, raw_a, raw_b, direction, offsets):
    key = raw_key.to(direction.dtype)
    key_scale = torch.sqrt(key.square().sum(-1, keepdim=True) + 1e-6)
    new_key = (key + 0.5 * key_scale * offsets[..., 2:3] * direction).to(raw_key.dtype)
    a = (raw_a.to(direction.dtype) + 2 * offsets[..., 0]).to(raw_a.dtype)
    b = (raw_b.to(direction.dtype) + 2 * offsets[..., 1]).to(raw_b.dtype)
    return new_key, a, b


def rich_reference_scan(kraw, addresses, uv, token, W, keydir, raw_a, raw_b,
                        A_log, dt_bias, initial, *, fp32_key=False):
    """Explicit differentiable projected recurrence used to qualify the CUDA kernel."""
    dtype = _work_dtype(kraw)
    state = initial
    keys, a_logits, b_logits = [], [], []
    with torch.autocast(kraw.device.type, enabled=False):
        for t in range(kraw.shape[1]):
            reads = torch.einsum('bhrk,bhak->bhar', state, addresses[:, t])
            offsets = _offsets(reads, uv[:, t], token[:, t], W)
            key, a, b = _apply_offsets(kraw[:, t], raw_a[:, t], raw_b[:, t], keydir[:, t], offsets)
            keys.append(key)
            a_logits.append(a)
            b_logits.append(b)
            nk = _unit(key.to(dtype))
            if not fp32_key:
                nk = nk.to(kraw.dtype).to(dtype)
            keep = torch.exp(-A_log.exp() * F.softplus(a.to(dtype) + dt_bias))
            write = b.to(dtype).sigmoid()
            old = torch.einsum('bhrk,bhk->bhr', state, nk)
            error = uv[:, t] - keep[..., None] * old
            state = keep[..., None, None] * state + (write[..., None] * error)[..., None] * nk[..., None, :]
    return torch.stack(keys, 1), torch.stack(a_logits, 1), torch.stack(b_logits, 1), state


class RichController(nn.Module):
    def __init__(self, heads, key_dim, value_dim, arm, backend='triton'):
        super().__init__()
        if arm not in {'same_memory', 'token_only'} or backend not in {'triton', 'torch'}:
            raise ValueError('Unknown rich controller arm or backend')
        self.arm, self.backend = arm, backend
        # The feature generators are active at initialization. Only the final
        # output coefficients start at zero, allowing them to learn on step one.
        self.value_projection = nn.Parameter(torch.randn(heads, VALUE_RANK, value_dim) / value_dim**0.5)
        self.fixed_addresses = nn.Parameter(torch.randn(heads, 2, key_dim) / key_dim**0.5)
        self.address_query_mix = nn.Parameter(torch.randn(heads, 3, key_dim))
        self.address_key_mix = nn.Parameter(torch.randn(heads, 3, key_dim))
        self.token_features = nn.Parameter(torch.randn(heads, key_dim, 4) / key_dim**0.5)
        self.token_weights = nn.Parameter(torch.zeros(heads, 4 + VALUE_RANK, CONTROLS))
        self.token_bias = nn.Parameter(torch.zeros(heads, CONTROLS))
        self.read_weights = nn.Parameter(torch.zeros(heads, FEATURES, CONTROLS))

    def forward(self, q, k, v, raw_a, raw_b, A_log, dt_bias, initial_state=None, *, fp32_key=False):
        dtype = _work_dtype(k)
        with torch.autocast(k.device.type, enabled=False):
            qf, kf = q.to(dtype), k.to(dtype)
            uv = torch.einsum('hrv,bthv->bthr', self.value_projection, v.to(dtype))
            mixed = (qf.unsqueeze(-2) * self.address_query_mix
                     + kf.unsqueeze(-2) * self.address_key_mix)
            directions = _unit(mixed)
            native = _unit(kf)
            # FLA's chunk kernel stores the normalized native key in its input
            # dtype; short fused inference keeps its normalized key in FP32.
            if not fp32_key:
                native = native.to(k.dtype).to(dtype)
            fixed = _unit(self.fixed_addresses).expand(*k.shape[:2], -1, -1, -1)
            addresses = torch.cat((native.unsqueeze(-2), fixed, directions[..., :2, :]), dim=-2)
            keydir = directions[..., 2, :]
            key_features = torch.einsum('bthk,hkf->bthf', kf, self.token_features)
            token_features = torch.cat((key_features, uv), dim=-1).tanh()
            token = torch.einsum('bthf,hfo->btho', token_features, self.token_weights) + self.token_bias

            if self.arm == 'token_only':
                # A same-sized token-only read bank from the current q/v pair.
                # None of the control signals can access this head's old state.
                similarity = torch.einsum('bthak,bthk->btha', addresses, _unit(qf))
                reads = similarity.unsqueeze(-1) * uv.unsqueeze(-2)
                offsets = _offsets(reads, uv, token, self.read_weights)
                return _apply_offsets(k, raw_a, raw_b, keydir, offsets)

            if initial_state is None:
                initial = uv.new_zeros((k.shape[0], k.shape[2], VALUE_RANK, k.shape[-1]))
            else:
                initial = torch.einsum('hrv,bhvk->bhrk', self.value_projection, initial_state.to(dtype))
            if self.backend == 'triton':
                from forecast_rich_feedback_triton import rich_scan
            else:
                rich_scan = rich_reference_scan
            key, a, b, _ = rich_scan(k, addresses, uv, token, self.read_weights, keydir,
                                     raw_a, raw_b, A_log, dt_bias, initial, fp32_key=fp32_key)
            return key, a, b


def _controlled_kernel(kernel, controller, fused_recurrent, **kw):
    if (not kw['state_v_first'] or not kw['use_gate_in_kernel']
            or not kw['use_beta_sigmoid_in_kernel'] or not kw['use_qk_l2norm_in_kernel']
            or kw['allow_neg_eigval'] or kw.get('cu_seqlens') is not None):
        raise ValueError('Unexpected native state, gate, key normalization, or packing convention')
    key, a, b = controller(kw['q'], kw['k'], kw['v'], kw['g'], kw['beta'],
                           kw['A_log'], kw['dt_bias'], kw['initial_state'], fp32_key=fused_recurrent)
    return kernel(**dict(kw, k=key, g=a, beta=b))


class RichFeedbackForecaster(ReferenceForecaster):
    """Pinned native GDN with five causal reads per head or its matched token control."""
    def __init__(self, config, arm, *, backend='triton'):
        if config['family'] != 'gated_deltanet':
            raise ValueError('Rich controllers require a Gated DeltaNet forecaster')
        super().__init__(config)
        self.arm = arm
        self.rich_feedback = nn.ModuleList()
        for block in self.backbone.layers:
            attention = block.attn
            if attention.num_v_heads != attention.num_heads:
                raise ValueError('Expected one value head per key head')
            ctrl = RichController(attention.num_heads, attention.head_k_dim, attention.head_v_dim, arm, backend)
            self.rich_feedback.append(ctrl)
            forward = type(attention).forward
            namespace = dict(forward.__globals__)
            for name, fused in (('chunk_gated_delta_rule', False), ('fused_recurrent_gated_delta_rule', True)):
                namespace[name] = partial(_controlled_kernel, namespace[name], ctrl, fused)
            scoped = FunctionType(forward.__code__, namespace, forward.__name__, forward.__defaults__, forward.__closure__)
            scoped.__kwdefaults__ = forward.__kwdefaults__
            attention.forward = MethodType(scoped, attention)

    def description(self):
        description = super().description()
        description.update(rich_feedback=self.arm, learned_fixed_addresses=2, token_dependent_addresses=2,
                           projected_value_rank=VALUE_RANK, control_dimensions=CONTROLS,
                           controller_parameters=sum(p.numel() for p in self.rich_feedback.parameters()),
                           projected_carry_source='native cached value-by-key memory',
                           token_control='current projected value times current query-address similarity')
        return description
