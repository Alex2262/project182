"""Autograd binding for the CUDA scan of a learned projection of GDN memory."""
import torch


class _RichScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kraw, addresses, uv, token, weights, keydir, raw_a, raw_b,
                a_log, dt_bias, initial, fp32_key, save_history):
        from forecast_rich_scan_forward import rich_scan_forward

        with torch.cuda.device(kraw.device):
            ck, a, b, final, history = rich_scan_forward(
                kraw, addresses, uv, token, weights, keydir, raw_a, raw_b,
                a_log, dt_bias, initial, fp32_key=fp32_key, save_history=save_history,
            )
        if save_history:
            ctx.fp32_key = fp32_key
            ctx.save_for_backward(
                kraw, addresses, uv, token, weights, keydir, a_log, dt_bias,
                history, ck, a, b,
            )
        return ck, a, b, final

    @staticmethod
    def backward(ctx, d_ck, d_a, d_b, d_final):
        import triton
        from forecast_rich_scan_backward import _backward

        (kraw, addresses, uv, token, weights, keydir, a_log, dt_bias,
         history, ck, a, b) = ctx.saved_tensors
        batch, length, heads, key_size = kraw.shape
        d_kraw = torch.empty_like(kraw)
        d_addresses = torch.empty_like(addresses)
        d_uv = torch.empty_like(uv)
        d_token = torch.empty_like(token)
        d_weights_by_series = weights.new_empty((batch, heads, 12, 3))
        d_keydir = torch.empty_like(keydir)
        d_raw_a, d_raw_b = torch.empty_like(a), torch.empty_like(b)
        d_alog_by_series = a_log.new_empty((batch, heads))
        d_dt_by_series = dt_bias.new_empty((batch, heads))
        d_initial = history.new_empty((batch, heads, 2, key_size))
        with torch.cuda.device(kraw.device):
            _backward[(batch * heads,)](
                kraw, addresses, uv, token, weights, keydir, a_log, dt_bias,
                history, ck, a, b, d_ck.contiguous(), d_a.contiguous(),
                d_b.contiguous(), d_final.contiguous(), d_kraw, d_addresses,
                d_uv, d_token, d_weights_by_series, d_keydir, d_raw_a, d_raw_b,
                d_alog_by_series, d_dt_by_series, d_initial,
                length, heads, key_size, triton.next_power_of_2(key_size),
                ctx.fp32_key, num_warps=4, enable_fp_fusion=False,
            )
        return (d_kraw, d_addresses, d_uv, d_token, d_weights_by_series.sum(dim=0),
                d_keydir, d_raw_a, d_raw_b, d_alog_by_series.sum(dim=0),
                d_dt_by_series.sum(dim=0), d_initial, None, None)


def rich_scan(kraw, addresses, uv, token, W, keydir, raw_a, raw_b,
              A_log, dt_bias, initial=None, *, fp32_key=False):
    """Return corrected raw keys, both raw gate logits, and the final projected memory.

    kraw and the raw gates use their native activation dtypes. For each (series,
    token, head) the state supplies two learned projections of the value dimension
    at each of five addresses. Its carry and all controller arithmetic use FP32.
    """
    if not kraw.is_cuda or kraw.ndim != 4 or min(kraw.shape) < 1:
        raise ValueError("Expected nonempty CUDA keys with shape [B,T,H,K]")
    batch, length, heads, key_size = kraw.shape
    bth = (batch, length, heads)
    carry_shape = (batch, heads, 2, key_size)
    if initial is None:
        initial = kraw.new_zeros(carry_shape, dtype=torch.float32)
    expected = (
        (addresses, (*bth, 5, key_size)), (uv, (*bth, 2)), (token, (*bth, 3)),
        (W, (heads, 12, 3)), (keydir, kraw.shape), (A_log, (heads,)),
        (dt_bias, (heads,)), (initial, carry_shape),
    )
    for field, shape in expected:
        if field.shape != shape or field.dtype != torch.float32 or field.device != kraw.device:
            raise ValueError(f"Expected controller tensor of shape {shape} in FP32 on {kraw.device}")
    for gate in (raw_a, raw_b):
        if gate.shape != bth or gate.device != kraw.device or not gate.is_floating_point():
            raise ValueError(f"Expected floating-point raw gate of shape {bth} on {kraw.device}")
    fields = (kraw, addresses, uv, token, W, keydir, raw_a, raw_b, A_log, dt_bias, initial)
    save_history = torch.is_grad_enabled() and any(field.requires_grad for field in fields)
    return _RichScan.apply(*(field.contiguous() for field in fields), fp32_key, save_history)
