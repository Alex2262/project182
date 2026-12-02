"""Layer-wise implementation of the same segmented training graph.

Projections, normalizations and MLPs operate on whole streams. Only recurrent
updates are sequential across chunks; convolution boundary inputs explicitly
preserve or stop gradients. Used only inside the training context manager.
"""
from contextlib import contextmanager
import sys
from types import MethodType
import torch
import torch.nn.functional as F


def boundary_convolution(x, weight, bias, arm, boundary=512, activation='silu', native=None):
    b, t, c = x.shape
    assert t % boundary == 0
    n = t // boundary
    k = weight.shape[-1]
    assert k <= boundary and weight.shape == (c, 1, k)
    blocks = x.reshape(b, n, boundary, c)
    if native is not None:
        # Keep the pinned FLA forward/backward kernels. Each chunk's incoming
        # convolution cache consists of the previous chunk's projected inputs.
        cache = None
        if arm != 'reset':
            older = blocks[:, :-1, -k:, :]
            if arm == 'detach': older = older.detach()
            cache = torch.cat((x.new_zeros(b, 1, k, c), older), dim=1)
            cache = cache.reshape(b*n, k, c).transpose(1, 2).contiguous()
        y, _ = native(x=blocks.reshape(b*n, boundary, c), cache=cache, output_final_state=False)
        return y.reshape(b, t, c)
    first = x.new_zeros(b, 1, k-1, c)
    older = blocks[:, :-1, -(k-1):, :]
    if arm == 'detach': older = older.detach()
    if arm == 'reset': older = torch.zeros_like(older)
    prefix = torch.cat((first, older), dim=1)
    padded = torch.cat((prefix, blocks), dim=2)
    # FLA's short convolution accumulates and applies SiLU before casting back.
    with torch.autocast(x.device.type, enabled=False):
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        y = torch.zeros((b, n, boundary, c), device=x.device, dtype=dtype)
        for j in range(k):
            y = y + padded[:, :, j:j+boundary, :].to(dtype) * weight[:, 0, j].to(dtype)
        if bias is not None: y = y + bias.to(dtype)
        if activation in ('silu', 'swish'): y = F.silu(y)
        elif activation is not None: raise ValueError(activation)
    return y.to(x.dtype).reshape(b, t, c)


def segmented_core(native, arm, boundary=512, **kwargs):
    assert kwargs.get('initial_state') is None
    assert kwargs.get('cu_seqlens') is None
    q = kwargs['q']; b, t = q.shape[:2]
    assert t % boundary == 0
    names = ('q', 'k', 'v', 'g', 'beta')
    if arm == 'reset':
        args = dict(kwargs)
        for name in names:
            a = kwargs[name]
            args[name] = a.reshape(b * (t // boundary), boundary, *a.shape[2:])
        args['output_final_state'] = False
        y, _ = native(**args)
        return y.reshape(b, t, *y.shape[2:]), None
    state = None; outputs = []
    for lo in range(0, t, boundary):
        args = dict(kwargs)
        for name in names: args[name] = kwargs[name][:, lo:lo+boundary]
        args.update(initial_state=state, output_final_state=True)
        y, state = native(**args)
        outputs.append(y)
        state = (state.detach() if arm == 'detach' else state).clone()
    return torch.cat(outputs, dim=1), state


@contextmanager
def layerwise_training(model, arm, boundary=512):
    assert arm in ('full', 'detach', 'reset')
    changes = []; missing = object()
    def replace(obj, name, value):
        changes.append((obj, name, obj.__dict__.get(name, missing)))
        setattr(obj, name, value)
    attentions = [layer.attn for layer in model.backbone.layers]
    module = sys.modules[type(attentions[0]).__module__]
    native = module.chunk_gated_delta_rule
    native_convs = {}
    def core(**kwargs): return segmented_core(native, arm, boundary, **kwargs)
    def conv(self, x, cache=None, output_final_state=False, cu_seqlens=None, **kwargs):
        assert cache is None and not output_final_state and cu_seqlens is None
        return boundary_convolution(x, self.weight, self.bias, arm, boundary, self.activation,
                                    native=native_convs[id(self)]), None
    try:
        replace(module, 'chunk_gated_delta_rule', core)
        for attn in attentions:
            replace(attn, '_use_fused_qkv_conv', MethodType(lambda self, **kw: False, attn))
            for name in ('q_conv1d', 'k_conv1d', 'v_conv1d'):
                m = getattr(attn, name)
                native_convs[id(m)] = m.forward
                replace(m, 'forward', MethodType(conv, m))
        yield
    finally:
        for obj, name, old in reversed(changes):
            if old is missing: delattr(obj, name)
            else: setattr(obj, name, old)


def backward_batch_fast(model, values, arm, tr):
    from forecast_fixed512_train import tokens_at
    batch, length, micro = tr['batch_size'], tr['length'], tr['microbatch_size']
    loss_value = torch.zeros((), device='cuda')
    with layerwise_training(model, arm):
        for off in range(0, batch, micro):
            v = values[off:off+micro]
            x = tokens_at(v, 0, length, 'cuda')
            target = torch.as_tensor(v[:, 2:], device='cuda', dtype=torch.float32)
            loss = (model(x)-target).square().sum()/(batch*length)
            loss.backward()
            loss_value += loss.detach()
    if not torch.isfinite(loss_value): raise FloatingPointError('Nonfinite loss')
    return float(loss_value)
