"""Per-position write (beta) and fade (alpha) schedules for the FLA GDN.

g(t) = min(1, T0/t)^p, t = 1-indexed transition count within a series.

beta modes : 'const'  beta unchanged
             'scaled' beta' = g * beta              (exact logit rescaling on b_proj)
alpha modes: 'const'  alpha unchanged
             'scaled' log alpha' = g * log alpha    (alpha' = alpha^g)
             'one'    alpha' = 1 exactly            (log alpha' = 0)
                      for t > T0 (test-time, Dhruv's beta_alpha1: state norms match
                      baseline before turn-on), or from t = 1 if alpha_one_from_start
                      (train-time arms, as the pilot's rls).

Beta: forward hook on b_proj (FLA applies the sigmoid in-kernel to the logits).

Alpha: FLA 0.6.0 fuses log alpha = -exp(A_log) * softplus(a_proj(x) + dt_bias)
into the kernel (use_gate_in_kernel=True) with an approximate ex2/lg2 softplus
whose absolute resolution is ~1e-7. Rescaling through the raw a_proj input
would therefore lose all relative precision on slow heads. Instead, for layers
whose alpha is scheduled, the kernel call is wrapped: log alpha is computed with
FLA's own fused_gdn_gate (same Triton softplus, autograd-capable), multiplied
by g in fp32 (exact where g == 1), and passed with use_gate_in_kernel=False.

Hooks are per position and differentiable, for test-time use on frozen models
and train-time arms. Positions are counted per layer, advance after each layer
call, and reset whenever the model is called without a carried state.
"""
import math
from contextlib import AbstractContextManager

import torch
from torch import nn

from forecast_beta_schedule import rescale_beta_logits

BETA_MODES = ('const', 'scaled')
ALPHA_MODES = ('const', 'scaled', 'one')

# Test-time grid of section 4: name -> (beta mode, alpha mode).
TEST_CONDITIONS = {
    'baseline': ('const', 'const'),
    'beta_only': ('scaled', 'const'),
    'alpha_slow_only': ('const', 'scaled'),
    'coupled_eq': ('scaled', 'scaled'),
    'alpha1_only': ('const', 'one'),
    'beta_alpha1': ('scaled', 'one'),
}

# Train-time arms of section 5: name -> (beta, alpha, heads, learned p).
TRAIN_ARMS = {
    'base': ('const', 'const', 'none', False),
    'split': ('scaled', 'const', 'half', False),
    'alpha1_only': ('const', 'one', 'half', False),
    'rls': ('scaled', 'one', 'half', False),
    'coupled_train': ('scaled', 'scaled', 'half', False),
    'learned2': ('scaled', 'const', 'all', True),
}

# id(A_log parameter) -> (schedule, layer) for layers whose alpha is scheduled.
_ALPHA_REGISTRY = {}
_PATCHED = False
# When set, every layer computes its gate out of kernel (fused_gdn_gate, then the
# kernel's chunk-local cumsum), scheduled or not. The out-of-kernel and in-kernel
# gates differ by 1-2 fp32 ulp, which the bf16 forward amplifies to ~5e-3 in
# predictions; routing every condition (baseline included) through one path makes
# conditions exactly comparable. Set by `precomputed_gate()`.
_FORCE = [False]
# id(A_log) -> last log-alpha tensor passed to the kernel (for checks only).
DEBUG_GATES = {}
_DEBUG = [False]


class precomputed_gate(AbstractContextManager):
    def __init__(self, debug=False):
        self.debug = debug

    def __enter__(self):
        _install_kernel_wrappers()
        self.prev = _FORCE[0], _DEBUG[0]
        _FORCE[0], _DEBUG[0] = True, self.debug
        return self

    def __exit__(self, *args):
        _FORCE[0], _DEBUG[0] = self.prev
        DEBUG_GATES.clear()


def _install_kernel_wrappers():
    global _PATCHED
    if _PATCHED:
        return
    import fla.layers.gated_deltanet as layer_mod
    from fla.ops.gated_delta_rule.gate import fused_gdn_gate

    def wrap(original):
        def wrapper(*args, **kw):
            entry = _ALPHA_REGISTRY.get(id(kw.get('A_log')))
            if (entry is None and not _FORCE[0]) or not kw.get('use_gate_in_kernel'):
                return original(*args, **kw)
            log_alpha = fused_gdn_gate(kw['g'], kw['A_log'], dt_bias=kw['dt_bias'], output_dtype=torch.float32)
            if entry is not None:
                schedule, layer = entry
                log_alpha = schedule.alpha_transform(layer, log_alpha)
            if _DEBUG[0]:
                DEBUG_GATES[id(kw['A_log'])] = log_alpha.detach().clone()
            kw = dict(kw, g=log_alpha, use_gate_in_kernel=False, A_log=None, dt_bias=None)
            return original(*args, **kw)
        wrapper.__wrapped__ = original
        return wrapper

    layer_mod.chunk_gated_delta_rule = wrap(layer_mod.chunk_gated_delta_rule)
    layer_mod.fused_recurrent_gated_delta_rule = wrap(layer_mod.fused_recurrent_gated_delta_rule)
    _PATCHED = True


def head_lists(spec, layers, heads):
    if spec == 'none':
        return [[] for _ in range(layers)]
    if spec == 'half':
        return [list(range(heads // 2)) for _ in range(layers)]
    if spec == 'all':
        return [list(range(heads)) for _ in range(layers)]
    assert isinstance(spec, list) and len(spec) == layers
    return [list(h) for h in spec]


class DecaySchedule(AbstractContextManager):
    """Install per-position beta/alpha schedules on chosen heads of every layer.

    learned=True registers per-layer, per-head p_direct (clamped >= 0, init
    p_init) on model.decay_schedule, so it is in the optimizer and the checkpoint.
    T0 stays fixed (user decision 2026-12-07; the pilot's learned2 also learned T0).
    """

    def __init__(self, model, heads, beta_mode, alpha_mode, t0, p=1.0, learned=False, p_init=0.1,
                 alpha_one_from_start=False):
        assert beta_mode in BETA_MODES and alpha_mode in ALPHA_MODES
        self.model, self.beta_mode, self.alpha_mode = model, beta_mode, alpha_mode
        layers = model.backbone.layers
        nh = layers[0].attn.num_heads
        assert all(b.attn.num_heads == nh and b.attn.num_v_heads == nh for b in layers)
        self.nh = nh
        self.heads = head_lists(heads, len(layers), nh)
        self.t0, self.p, self.learned = float(t0), float(p), learned
        self.alpha_one_from_start = alpha_one_from_start
        if learned:
            assert beta_mode == 'scaled' and alpha_mode == 'const'
            if not hasattr(model, 'decay_schedule'):
                # torch.full consumes no RNG; other weights' initialization is unchanged.
                dev = layers[0].attn.A_log.device
                model.decay_schedule = nn.ParameterDict(dict(
                    p_direct=nn.Parameter(torch.full((len(layers), nh), float(p_init), device=dev))))
        self.positions = [0] * len(layers)
        self.handles = []
        self.masks = {}
        self.active = any(self.heads) and (beta_mode != 'const' or alpha_mode != 'const')

    # ---- schedule -------------------------------------------------------
    def mask(self, layer, device):
        key = (layer, device)
        if key not in self.masks:
            m = torch.zeros(self.nh, dtype=torch.bool, device=device)
            m[self.heads[layer]] = True
            self.masks[key] = m
        return self.masks[key]

    def factor(self, layer, start, length, device):
        """g as (length, heads) fp32; exactly 1 where t <= T0 or head unscheduled."""
        t = torch.arange(start + 1, start + length + 1, device=device, dtype=torch.float32)
        if self.learned:
            s = self.model.decay_schedule
            p = s['p_direct'][layer].float().clamp(min=0.)
            log_ratio = (math.log(self.t0) - torch.log(t)).clamp(max=0.)[:, None]
            g = torch.exp(p[None, :] * log_ratio)
        else:
            g = (self.t0 / t).clamp(max=1.).pow(self.p)[:, None].expand(length, self.nh)
        return torch.where(self.mask(layer, device)[None, :], g, torch.ones_like(g))

    def needs_change(self, start, length):
        return self.learned or start + length > self.t0

    def alpha_transform(self, layer, log_alpha):
        """log_alpha: (B, T, H) fp32 from the fused gate."""
        mask = self.mask(layer, log_alpha.device)[None, None, :]
        start, length = self.positions[layer], log_alpha.shape[1]
        if self.alpha_mode == 'one':
            if not self.alpha_one_from_start:
                if start + length <= self.t0:
                    return log_alpha
                t = torch.arange(start + 1, start + length + 1, device=log_alpha.device)
                mask = mask & (t > self.t0)[None, :, None]
            return torch.where(mask, torch.zeros_like(log_alpha), log_alpha)
        if not self.needs_change(start, length):
            return log_alpha
        return log_alpha * self.factor(layer, start, length, log_alpha.device)[None]

    # ---- hooks ----------------------------------------------------------
    def _pre_forward(self, module, args, kwargs):
        if kwargs.get('states') is None and (len(args) < 2 or args[1] is None):
            self.positions = [0] * len(self.positions)

    def _beta_hook(self, layer):
        def hook(module, args, raw):
            start = self.positions[layer]
            if not self.needs_change(start, raw.shape[1]):
                return raw
            return rescale_beta_logits(raw, self.factor(layer, start, raw.shape[1], raw.device)[None])
        return hook

    def _advance(self, layer):
        def hook(module, args, kwargs, output):
            hidden = args[0] if args else kwargs['hidden_states']
            self.positions[layer] += hidden.shape[1]
        return hook

    def __enter__(self):
        if not self.active:
            return self
        _install_kernel_wrappers()
        self.handles.append(self.model.register_forward_pre_hook(self._pre_forward, with_kwargs=True))
        self._registered = []
        for layer, block in enumerate(self.model.backbone.layers):
            if not self.heads[layer]:
                continue
            a = block.attn
            if self.beta_mode == 'scaled':
                self.handles.append(a.b_proj.register_forward_hook(self._beta_hook(layer)))
            if self.alpha_mode != 'const':
                assert id(a.A_log) not in _ALPHA_REGISTRY, 'nested alpha schedules'
                _ALPHA_REGISTRY[id(a.A_log)] = (self, layer)
                self._registered.append(id(a.A_log))
            self.handles.append(a.register_forward_hook(self._advance(layer), with_kwargs=True))
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for key in getattr(self, '_registered', []):
            _ALPHA_REGISTRY.pop(key, None)
        self._registered = []

    def p_values(self):
        if not self.learned:
            return None
        s = self.model.decay_schedule
        return dict(p=s['p_direct'].detach().clamp(min=0).cpu().tolist(), t0=self.t0)
