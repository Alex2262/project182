"""CUDA forward pass for the two-row projection of a rich controller's own memory."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _features(c0, c1, address_ptr, uv0, uv1, K: tl.constexpr, BK: tl.constexpr):
    """Read five addresses, append the native innovation, interleave projected rows."""
    slot = tl.arange(0, 8)
    channel = tl.arange(0, BK)
    address = tl.load(address_ptr + slot[:, None] * K + channel[None, :],
                      (slot[:, None] < 5) & (channel[None, :] < K), other=0.0)
    read0 = tl.sum(address * c0[None, :], axis=1)
    read1 = tl.sum(address * c1[None, :], axis=1)
    native0 = tl.sum(tl.where(slot == 0, read0, 0.0), axis=0)
    native1 = tl.sum(tl.where(slot == 0, read1, 0.0), axis=0)
    features0 = tl.where(slot == 5, uv0 - native0, read0)
    features1 = tl.where(slot == 5, uv1 - native1, read1)
    return libdevice.tanh(tl.reshape(tl.join(features0, features1), (16,)))


@triton.jit
def _controller(features, weights, token_ptr):
    """Return the three bounded corrections padded by one unused zero."""
    out = tl.arange(0, 4)
    token_input = tl.load(token_ptr + out, out < 3, other=0.0)
    return libdevice.tanh(token_input + tl.sum(features[:, None] * weights, axis=0))


@triton.jit
def _controller_weights(weight_ptr):
    feature = tl.arange(0, 16)
    out = tl.arange(0, 4)
    return tl.load(weight_ptr + 3 * feature[:, None] + out[None, :],
                   (feature[:, None] < 12) & (out[None, :] < 3), other=0.0)


@triton.jit
def _forward(KRAW, ADDRESSES, UV, TOKEN, WEIGHTS, KEYDIR, RAW_A, RAW_B, A_LOG,
             DT_BIAS, INITIAL, OUT_KEY, OUT_A, OUT_B, FINAL, HISTORY, T,
             H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
             FP32_KEY: tl.constexpr, SAVE_HISTORY: tl.constexpr):
    # The controller reads only U S, whose two rows can remain on chip for this scan.
    bh = tl.program_id(0)
    batch, head = bh // H, bh % H
    channel = tl.arange(0, BK)
    active = channel < K
    state_index = bh * 2 * K + channel
    c0 = tl.load(INITIAL + state_index, active, other=0.0)
    c1 = tl.load(INITIAL + state_index + K, active, other=0.0)
    decay_rate = tl.exp(tl.load(A_LOG + head))
    bias = tl.load(DT_BIAS + head)
    weights = _controller_weights(WEIGHTS + head * 12 * 3)
    out = tl.arange(0, 4)
    for step in range(T):
        pos = (batch * T + step) * H + head
        if SAVE_HISTORY:
            tl.store(HISTORY + pos * 2 * K + channel, c0, active)
            tl.store(HISTORY + pos * 2 * K + K + channel, c1, active)
        uv0 = tl.load(UV + pos * 2)
        uv1 = tl.load(UV + pos * 2 + 1)
        features = _features(c0, c1, ADDRESSES + pos * 5 * K, uv0, uv1, K, BK)
        correction = _controller(features, weights, TOKEN + pos * 3)
        correction_a = tl.sum(tl.where(out == 0, correction, 0.0), axis=0)
        correction_b = tl.sum(tl.where(out == 1, correction, 0.0), axis=0)
        correction_k = tl.sum(tl.where(out == 2, correction, 0.0), axis=0)
        ra = tl.load(RAW_A + pos).to(tl.float32)
        rb = tl.load(RAW_B + pos).to(tl.float32)
        k = tl.load(KRAW + pos * K + channel, active, other=0.0).to(tl.float32)
        direction = tl.load(KEYDIR + pos * K + channel, active, other=0.0)
        key_scale = tl.sqrt(tl.sum(k * k, axis=0) + 1.e-6)
        ck = (k + 0.5 * key_scale * correction_k * direction).to(KRAW.dtype.element_ty)
        ra_native = (ra + 2.0 * correction_a).to(RAW_A.dtype.element_ty)
        rb_native = (rb + 2.0 * correction_b).to(RAW_B.dtype.element_ty)
        tl.store(OUT_KEY + pos * K + channel, ck, active)
        tl.store(OUT_A + pos, ra_native)
        tl.store(OUT_B + pos, rb_native)

        # Match both native casts; late differences in a BF16 gate can change the carry.
        ck_fp32 = ck.to(tl.float32)
        nk = ck_fp32 * (1.0 / tl.sqrt(tl.sum(ck_fp32 * ck_fp32, axis=0) + 1.e-6))
        if not FP32_KEY:
            nk = nk.to(KRAW.dtype.element_ty).to(tl.float32)
        x = ra_native.to(tl.float32) + bias
        softplus = tl.where(x > 20., x, libdevice.log1p(tl.exp(tl.minimum(x, 20.))))
        keep = tl.exp(-decay_rate * softplus)
        write = tl.sigmoid(rb_native.to(tl.float32))
        read0 = tl.sum(c0 * nk, axis=0)
        read1 = tl.sum(c1 * nk, axis=0)
        c0 = keep * c0 + write * (uv0 - keep * read0) * nk
        c1 = keep * c1 + write * (uv1 - keep * read1) * nk
    tl.store(FINAL + state_index, c0, active)
    tl.store(FINAL + state_index + K, c1, active)


def rich_scan_forward(kraw, addresses, uv, token, W, keydir, raw_a, raw_b, A_log,
                      dt_bias, initial, *, fp32_key=False, save_history=False):
    """Forward launch for contiguous, validated inputs from the autograd binding."""
    batch, steps, heads, key_width = kraw.shape
    corrected_key = torch.empty_like(kraw)
    corrected_a, corrected_b = torch.empty_like(raw_a), torch.empty_like(raw_b)
    final = torch.empty_like(initial)
    history = initial.new_empty((batch, steps, heads, 2, key_width)) if save_history else None
    _forward[(batch * heads,)](
        kraw, addresses, uv, token, W, keydir, raw_a, raw_b, A_log, dt_bias,
        initial, corrected_key, corrected_a, corrected_b, final,
        history if save_history else initial, steps, heads, key_width,
        triton.next_power_of_2(key_width), fp32_key, save_history,
        num_warps=2, enable_fp_fusion=False,
    )
    return corrected_key, corrected_a, corrected_b, final, history
