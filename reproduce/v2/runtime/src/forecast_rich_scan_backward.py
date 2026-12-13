"""Reverse through the projected state, state reads, gated writes, and rotated keys."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from forecast_rich_scan_forward import _controller, _controller_weights, _features


@triton.jit
def _backward(KRAW, ADDRS, UV, TOKEN, W, KEYDIR, AL, DT, HISTORY, CK, GA, GB,
              DCK, DGA, DGB, DFINAL, DKRAW, DADDRS, DUV, DTOKEN, DW_BATCH,
              DKEYDIR, DRA, DRB, DAL_BATCH, DDT_BATCH, DINIT, T,
              H: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, FP32_KEY: tl.constexpr):
    bh = tl.program_id(0)
    batch, head = bh // H, bh % H
    channel = tl.arange(0, BLOCK)
    slot = tl.arange(0, 8)
    feature = tl.arange(0, 16)
    out = tl.arange(0, 4)
    valid = channel < K
    valid_addresses = (slot[:, None] < 5) & (channel[None, :] < K)
    valid_weights = (feature[:, None] < 12) & (out[None, :] < 3)
    state_index = bh * 2 * K + channel
    dc0 = tl.load(DFINAL + state_index, valid, other=0.).to(tl.float32)
    dc1 = tl.load(DFINAL + state_index + K, valid, other=0.).to(tl.float32)
    weights = _controller_weights(W + head * 36)
    decay_rate = tl.exp(tl.load(AL + head))
    bias = tl.load(DT + head)
    d_weight = tl.full((16, 4), 0., tl.float32)
    d_lograte, d_bias = 0., 0.
    for rev in range(T):
        pos = (batch * T + T - 1 - rev) * H + head
        c0 = tl.load(HISTORY + pos * 2 * K + channel, valid, other=0.)
        c1 = tl.load(HISTORY + pos * 2 * K + K + channel, valid, other=0.)
        uv0 = tl.load(UV + pos * 2)
        uv1 = tl.load(UV + pos * 2 + 1)
        addr_base = ADDRS + pos * 5 * K
        features = _features(c0, c1, addr_base, uv0, uv1, K, BLOCK)
        corr = _controller(features, weights, TOKEN + pos * 3)
        corr_k = tl.sum(tl.where(out == 2, corr, 0.), axis=0)

        ck = tl.load(CK + pos * K + channel, valid, other=0.).to(tl.float32)
        inv_norm = 1. / tl.sqrt(tl.sum(ck * ck, axis=0) + 1.e-6)
        unit_fp32 = ck * inv_norm
        nk = unit_fp32
        if not FP32_KEY:
            nk = nk.to(KRAW.dtype.element_ty).to(tl.float32)
        ra = tl.load(GA + pos).to(tl.float32)
        rb = tl.load(GB + pos).to(tl.float32)
        x = ra + bias
        softplus = tl.where(x > 20., x, libdevice.log1p(tl.exp(tl.minimum(x, 20.))))
        log_keep = -decay_rate * softplus
        keep = tl.exp(log_keep)
        write = tl.sigmoid(rb)

        # C' = keep*C + write*(Uv - keep*C*nk) outer nk.
        r0, r1 = tl.sum(c0 * nk, axis=0), tl.sum(c1 * nk, axis=0)
        e0, e1 = uv0 - keep * r0, uv1 - keep * r1
        s0, s1 = tl.sum(dc0 * nk, axis=0), tl.sum(dc1 * nk, axis=0)
        d_write = s0 * e0 + s1 * e1
        d_keep = tl.sum(dc0 * c0 + dc1 * c1, axis=0) - write * (s0 * r0 + s1 * r1)
        d_nk = write * (dc0 * e0 + dc1 * e1 - keep * (c0 * s0 + c1 * s1))
        next_dc0 = keep * (dc0 - write * s0 * nk)
        next_dc1 = keep * (dc1 - write * s1 * nk)

        d_logkeep = d_keep * keep
        d_x = -d_logkeep * decay_rate * tl.where(x > 20., 1., tl.sigmoid(x))
        d_lograte += d_logkeep * log_keep
        d_bias += d_x
        temporal_a = d_x.to(GA.dtype.element_ty).to(tl.float32)
        temporal_b = (d_write * write * (1. - write)).to(GB.dtype.element_ty).to(tl.float32)
        d_a = (tl.load(DGA + pos).to(tl.float32) + temporal_a).to(GA.dtype.element_ty).to(tl.float32)
        d_b = (tl.load(DGB + pos).to(tl.float32) + temporal_b).to(GB.dtype.element_ty).to(tl.float32)
        tl.store(DRA + pos, d_a)
        tl.store(DRB + pos, d_b)

        # The native normalized-key path casts in chunk mode. Reverse the same
        # cast before differentiating the FP32 normalization of the rounded key.
        if not FP32_KEY:
            d_nk = d_nk.to(KRAW.dtype.element_ty).to(tl.float32)
        d_ck = inv_norm * (d_nk - unit_fp32 * tl.sum(unit_fp32 * d_nk, axis=0))
        temporal_k = d_ck.to(CK.dtype.element_ty).to(tl.float32)
        d_key = (temporal_k + tl.load(DCK + pos * K + channel, valid, other=0.).to(tl.float32)).to(CK.dtype.element_ty).to(tl.float32)
        raw = tl.load(KRAW + pos * K + channel, valid, other=0.).to(tl.float32)
        direction = tl.load(KEYDIR + pos * K + channel, valid, other=0.)
        scale = tl.sqrt(tl.sum(raw * raw, axis=0) + 1.e-6)
        d_along = tl.sum(d_key * direction, axis=0)
        tl.store(DKRAW + pos * K + channel, d_key + (0.5 * corr_k * d_along / scale) * raw, valid)
        tl.store(DKEYDIR + pos * K + channel, (0.5 * scale * corr_k) * d_key, valid)

        # The two logit corrections and the key rotation share both nonlinear
        # stages. Accumulate one weight gradient per series/head to avoid atomics.
        d_corr = tl.where(out == 0, 2. * d_a, tl.where(out == 1, 2. * d_b,
                          tl.where(out == 2, 0.5 * scale * d_along, 0.)))
        d_token = d_corr * (1. - corr * corr)
        tl.store(DTOKEN + pos * 3 + out, d_token, out < 3)
        d_weight += features[:, None] * d_token[None, :]
        d_feature = (1. - features * features) * tl.sum(weights * d_token[None, :], axis=1)
        d_read0, d_read1 = tl.split(tl.reshape(d_feature, (8, 2)))
        d_innov0 = tl.sum(tl.where(slot == 5, d_read0, 0.), axis=0)
        d_innov1 = tl.sum(tl.where(slot == 5, d_read1, 0.), axis=0)
        tl.store(DUV + pos * 2, write * s0 + d_innov0)
        tl.store(DUV + pos * 2 + 1, write * s1 + d_innov1)
        d_read0 = tl.where(slot < 5, d_read0 - tl.where(slot == 0, d_innov0, 0.), 0.)
        d_read1 = tl.where(slot < 5, d_read1 - tl.where(slot == 0, d_innov1, 0.), 0.)
        address_index = slot[:, None] * K + channel[None, :]
        address = tl.load(addr_base + address_index, valid_addresses, other=0.)
        tl.store(DADDRS + pos * 5 * K + address_index,
                 d_read0[:, None] * c0[None, :] + d_read1[:, None] * c1[None, :], valid_addresses)
        dc0 = next_dc0 + tl.sum(d_read0[:, None] * address, axis=0)
        dc1 = next_dc1 + tl.sum(d_read1[:, None] * address, axis=0)

    tl.store(DW_BATCH + bh * 36 + feature[:, None] * 3 + out[None, :], d_weight, valid_weights)
    tl.store(DAL_BATCH + bh, d_lograte)
    tl.store(DDT_BATCH + bh, d_bias)
    tl.store(DINIT + state_index, dc0, valid)
    tl.store(DINIT + state_index + K, dc1, valid)
