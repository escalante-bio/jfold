"""Tests for Hopper (SM90) and Blackwell (SM100) Pallas Mosaic GPU & Triton kernels in `jfold.kernels`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def assert_finite(tree):
    for x in jax.tree.leaves(tree):
        assert np.all(np.isfinite(np.asarray(x)))


def rel_err(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))

from jfold.kernels import (
    LOG2E,
    can_use_gated,
    can_use_gated_fp8,
    can_use_local_window_attn,
    can_use_qkvg_attn,
    can_use_tri_attn_qkvg,
    can_use_triton_layer_norm,
    fp8_matmul,
    fused_qkvg_attention,
    gated_projection,
    gated_projection_fp8,
    is_hopper,
    is_mosaic_gpu,
    layer_norm_fp8,
    local_window_attention,
    quantize_fp8_channel,
    triangle_attention_qkvg,
)

needs_mosaic_gpu = pytest.mark.skipif(
    not is_mosaic_gpu(),
    reason="Pallas Mosaic GPU kernels require a Hopper (SM90) or Blackwell (SM100) GPU",
)
needs_hopper = pytest.mark.skipif(
    not is_hopper(),
    reason="Fused-QKVG TriangleAttention Mosaic GPU kernel is Hopper-only (SM100 uses cuDNN)",
)


@needs_mosaic_gpu
@pytest.mark.parametrize("mode", ["silu", "sigmoid"])
@pytest.mark.parametrize("dual_in", [False, True], ids=["shared-x", "dual-x"])
@pytest.mark.parametrize("rows", [4096, 4113], ids=["aligned", "unaligned"])
@pytest.mark.parametrize("with_bias_and_mask", [False, True], ids=["plain", "bias+mask"])
def test_gated_projection_matches_reference(mode, dual_in, rows, with_bias_and_mask):
    """Check BF16 `gated_projection` matches pure JAX across aligned/unaligned shapes,
    dual inputs, biases, masks, and gradients."""
    k = jax.random.split(jax.random.key(0), 7)
    dim_k, dim_n = 128, 256
    xa = jax.random.normal(k[0], (rows, dim_k), jnp.bfloat16)
    xb = jax.random.normal(k[1], (rows, dim_k), jnp.bfloat16) if dual_in else None
    wa = jax.random.normal(k[2], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    wb = jax.random.normal(k[3], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    ba = jax.random.normal(k[4], (dim_n,), jnp.float32) * 0.1 if with_bias_and_mask else None
    bb = jax.random.normal(k[5], (dim_n,), jnp.float32) * 0.1 if with_bias_and_mask else None
    mask = (jax.random.uniform(k[6], (rows,)) > 0.2) if with_bias_and_mask else None

    assert can_use_gated(xa, wa, wb, xb)
    ref = jax.jit(
        lambda *a: gated_projection(
            *a[:3], xb=a[3], ba=a[4], bb=a[5], mask=a[6], mode=mode, use_mosaic_gpu=False
        )
    )(xa, wa, wb, xb, ba, bb, mask)
    got = jax.jit(
        lambda *a: gated_projection(
            *a[:3], xb=a[3], ba=a[4], bb=a[5], mask=a[6], mode=mode, use_mosaic_gpu=True
        )
    )(xa, wa, wb, xb, ba, bb, mask)

    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert rel_err(got, ref) < 2e-2

    g_ref = jax.jit(
        jax.grad(
            lambda x: gated_projection(
                x, wa, wb, xb=xb, ba=ba, bb=bb, mask=mask, mode=mode, use_mosaic_gpu=False
            )
            .astype(jnp.float32)
            .sum()
        )
    )(xa)
    g_got = jax.jit(
        jax.grad(
            lambda x: gated_projection(
                x, wa, wb, xb=xb, ba=ba, bb=bb, mask=mask, mode=mode, use_mosaic_gpu=True
            )
            .astype(jnp.float32)
            .sum()
        )
    )(xa)
    assert_finite((got, g_got))
    assert rel_err(g_got, g_ref) < 1e-2


@needs_mosaic_gpu
def test_gated_projection_vmap():
    """Check vmap over both shared weights (flattened into one kernel) and per-example weights."""
    k = jax.random.split(jax.random.key(1), 4)
    xs = jax.random.normal(k[0], (3, 4096, 128), jnp.bfloat16)
    wa = jax.random.normal(k[1], (256, 128), jnp.bfloat16) * (128**-0.5)
    wb = jax.random.normal(k[2], (256, 128), jnp.bfloat16) * (128**-0.5)
    masks = jax.random.uniform(k[3], (3, 4096)) > 0.1

    ref = jax.jit(
        jax.vmap(lambda x, m: gated_projection(x, wa, wb, mask=m, mode="sigmoid", use_mosaic_gpu=False))
    )(xs, masks)
    got = jax.jit(
        jax.vmap(lambda x, m: gated_projection(x, wa, wb, mask=m, mode="sigmoid", use_mosaic_gpu=True))
    )(xs, masks)
    assert rel_err(got, ref) < 1e-2

    was = jnp.stack([wa, -wa, 0.5 * wa])
    wbs = jnp.stack([wb, 0.5 * wb, -wb])
    got_bw = jax.jit(
        jax.vmap(lambda x, a, b: gated_projection(x, a, b, mode="silu", use_mosaic_gpu=True))
    )(xs, was, wbs)
    ref_bw = jax.jit(
        jax.vmap(lambda x, a, b: gated_projection(x, a, b, mode="silu", use_mosaic_gpu=False))
    )(xs, was, wbs)
    assert rel_err(got_bw, ref_bw) < 1e-5


def test_gated_projection_fallback_conditions():
    """Verify small M, non-bf16 dtype, and unaligned K/N fall back cleanly without error."""
    k = jax.random.split(jax.random.key(2), 3)
    x_small = jax.random.normal(k[0], (32, 128), jnp.bfloat16)
    wa = jax.random.normal(k[1], (256, 128), jnp.bfloat16)
    wb = jax.random.normal(k[2], (256, 128), jnp.bfloat16)
    assert not can_use_gated(x_small, wa, wb)
    out = jax.jit(lambda x: gated_projection(x, wa, wb, mode="silu"))(x_small)
    ref = jax.jit(lambda x: gated_projection(x, wa, wb, mode="silu", use_mosaic_gpu=False))(x_small)
    assert rel_err(out, ref) < 1e-6

    x_f32 = jax.random.normal(k[0], (4096, 128), jnp.float32)
    assert not can_use_gated(x_f32, wa, wb)
    x_k64 = jax.random.normal(k[0], (4096, 64), jnp.bfloat16)
    w_k64 = jax.random.normal(k[1], (128, 64), jnp.bfloat16)
    assert not can_use_gated(x_k64, w_k64, w_k64)
    out_k64 = jax.jit(lambda x: gated_projection(x, w_k64, w_k64, mode="sigmoid"))(x_k64)
    ref_k64 = jax.jit(
        lambda x: gated_projection(x, w_k64, w_k64, mode="sigmoid", use_mosaic_gpu=False)
    )(x_k64)
    assert rel_err(out_k64, ref_k64) < 1e-6
    x_odd = jax.random.normal(k[0], (4096, 48), jnp.bfloat16)
    w_odd = jax.random.normal(k[1], (96, 48), jnp.bfloat16)
    assert not can_use_gated(x_odd, w_odd, w_odd)


@needs_mosaic_gpu
@pytest.mark.parametrize("rows", [4096, 4113], ids=["aligned", "unaligned"])
def test_gated_projection_channel_major_and_residual(rows):
    """Check `channel_major=True` and fused `residual` epilogue match pure JAX + vmap."""
    k = jax.random.split(jax.random.key(5), 6)
    dim_k, dim_n = 128, 512
    xa = jax.random.normal(k[0], (rows, dim_k), jnp.bfloat16)
    xb = jax.random.normal(k[1], (rows, dim_k), jnp.bfloat16)
    wa = jax.random.normal(k[2], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    wb = jax.random.normal(k[3], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    mask = jax.random.uniform(k[4], (rows,)) > 0.2
    res = jax.random.normal(k[5], (rows, dim_n), jnp.bfloat16)

    ref_cm = jax.jit(
        lambda x: gated_projection(
            x, wa, wb, mask=mask, mode="sigmoid", channel_major=True, use_mosaic_gpu=False
        )
    )(xa)
    got_cm = jax.jit(
        lambda x: gated_projection(
            x, wa, wb, mask=mask, mode="sigmoid", channel_major=True, use_mosaic_gpu=True
        )
    )(xa)
    assert got_cm.shape == (dim_n, rows)
    assert rel_err(got_cm, ref_cm) < 2e-2

    ref_res = jax.jit(
        lambda x, r: gated_projection(
            x, wa, wb, xb=xb, residual=r, mode="sigmoid", use_mosaic_gpu=False
        )
    )(xa, res)
    got_res = jax.jit(
        lambda x, r: gated_projection(
            x, wa, wb, xb=xb, residual=r, mode="sigmoid", use_mosaic_gpu=True
        )
    )(xa, res)
    assert got_res.shape == (rows, dim_n)
    assert rel_err(got_res, ref_res) < 2e-2

    xs = jnp.stack([xa, -xa])
    rs = jnp.stack([res, 0.5 * res])
    got_vcm = jax.jit(
        jax.vmap(lambda x: gated_projection(x, wa, wb, mode="sigmoid", channel_major=True))
    )(xs)
    ref_vcm = jax.jit(
        jax.vmap(
            lambda x: gated_projection(
                x, wa, wb, mode="sigmoid", channel_major=True, use_mosaic_gpu=False
            )
        )
    )(xs)
    assert got_vcm.shape == (2, dim_n, rows)
    assert rel_err(got_vcm, ref_vcm) < 2e-2

    got_vres = jax.jit(
        jax.vmap(lambda x, r: gated_projection(x, wa, wb, residual=r, mode="sigmoid"))
    )(xs, rs)
    ref_vres = jax.jit(
        jax.vmap(
            lambda x, r: gated_projection(
                x, wa, wb, residual=r, mode="sigmoid", use_mosaic_gpu=False
            )
        )
    )(xs, rs)
    assert rel_err(got_vres, ref_vres) < 2e-2


@needs_hopper
@pytest.mark.parametrize(
    ("rows", "seq_len", "heads", "head_dim"),
    [
        (128, 128, 4, 32),  # pinned 2-WG path (T=128, D=32)
        (256, 256, 4, 32),  # pinned 4-WG path (T=256, D=32)
        (64, 384, 4, 32),  # pinned 2-WG path (T=384, D=32)
        (64, 640, 4, 32),  # streaming path (T > 512, D=32)
        (64, 256, 4, 64),  # streaming path (T=256, D=64)
        (130, 150, 4, 32),  # unaligned R and T (padded)
    ],
    ids=["t128-d32", "t256-d32", "t384-d32", "t640-d32", "t256-d64", "unaligned"],
)
@pytest.mark.parametrize("col_mode", [False, True], ids=["row", "col"])
def test_triangle_attention_qkvg_matches_reference(rows, seq_len, heads, head_dim, col_mode):
    """Check fused-QKVG `triangle_attention_qkvg` (pinned & streaming, row & col, bias_is_log2e)."""
    k = jax.random.split(jax.random.key(17), 3)
    shape = (seq_len, rows, 4, heads, head_dim) if col_mode else (rows, seq_len, 4, heads, head_dim)
    qkvg = jax.random.normal(k[0], shape, jnp.bfloat16)
    bias = jax.random.normal(k[1], (heads, seq_len, seq_len), jnp.bfloat16)
    key_mask = jnp.arange(seq_len) < (seq_len - 7)
    bias = jnp.where(key_mask, bias, jnp.finfo(jnp.bfloat16).min / 2)
    bias_l2 = (jnp.maximum(bias.astype(jnp.float32), -1e9) * LOG2E).astype(jnp.bfloat16)

    assert can_use_tri_attn_qkvg(qkvg, bias, col_mode=col_mode)
    ref = jax.jit(lambda x, b: triangle_attention_qkvg(x, b, col_mode=col_mode, use_mosaic_gpu=False))(
        qkvg, bias
    )
    got = jax.jit(lambda x, b: triangle_attention_qkvg(x, b, col_mode=col_mode, use_mosaic_gpu=True))(
        qkvg, bias
    )
    got_l2 = jax.jit(
        lambda x, b: triangle_attention_qkvg(
            x, b, col_mode=col_mode, bias_is_log2e=True, use_mosaic_gpu=True
        )
    )(qkvg, bias_l2)
    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert_finite((got, got_l2))
    assert rel_err(got, ref) < 2e-2
    assert rel_err(got_l2, ref) < 2e-2


@needs_hopper
@pytest.mark.parametrize("col_mode", [False, True], ids=["row", "col"])
def test_triangle_attention_qkvg_vmap_and_grad(col_mode):
    """Check vmap and grad for `triangle_attention_qkvg`."""
    k = jax.random.split(jax.random.key(29), 2)
    rows, seq_len, heads, head_dim = 128, 256, 4, 32
    shape = (seq_len, rows, 4, heads, head_dim) if col_mode else (rows, seq_len, 4, heads, head_dim)
    qkvg = jax.random.normal(k[0], shape, jnp.bfloat16)
    bias = jax.random.normal(k[1], (heads, seq_len, seq_len), jnp.bfloat16)

    qkvg2 = jnp.stack([qkvg, -qkvg])
    bias2 = jnp.stack([bias, 0.5 * bias])
    got_v = jax.jit(
        jax.vmap(lambda x, b: triangle_attention_qkvg(x, b, col_mode=col_mode, use_mosaic_gpu=True))
    )(qkvg2, bias2)
    ref_v = jax.jit(
        jax.vmap(lambda x, b: triangle_attention_qkvg(x, b, col_mode=col_mode, use_mosaic_gpu=False))
    )(qkvg2, bias2)
    assert rel_err(got_v, ref_v) < 2e-2

    g = jax.jit(
        jax.grad(
            lambda x: triangle_attention_qkvg(x, bias, col_mode=col_mode, use_mosaic_gpu=True)
            .astype(jnp.float32)
            .sum()
        )
    )(qkvg)
    assert_finite(g)


@needs_mosaic_gpu
@pytest.mark.parametrize(
    ("seq_len", "heads", "head_dim"),
    [
        (128, 4, 32),
        (256, 8, 48),
        (488, 16, 48),  # OpenDDE-v2 structural token shape (unaligned)
        (300, 4, 64),
    ],
    ids=["m128-d32", "m256-d48", "m488-d48", "m300-d64"],
)
def test_fused_qkvg_attention_matches_reference(seq_len, heads, head_dim):
    """Check Hopper Mosaic GPU `fused_qkvg_attention` across batched, vmapped, and grad paths."""
    k = jax.random.split(jax.random.key(11), 2)
    qkvg = jax.random.normal(k[0], (4, seq_len, 4, heads, head_dim), jnp.bfloat16)
    bias = jax.random.normal(k[1], (heads, seq_len, seq_len), jnp.bfloat16)
    bias = jnp.where(jnp.arange(seq_len) < (seq_len - 5), bias, jnp.bfloat16(-1e9))

    assert can_use_qkvg_attn(qkvg, bias)
    ref = jax.jit(lambda x, b: fused_qkvg_attention(x, b, use_mosaic_gpu=False))(qkvg, bias)
    got = jax.jit(lambda x, b: fused_qkvg_attention(x, b, use_mosaic_gpu=True))(qkvg, bias)
    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert_finite(got)
    assert rel_err(got, ref) < 2e-2

    got_v = jax.jit(jax.vmap(lambda x: fused_qkvg_attention(x, bias, use_mosaic_gpu=True)))(qkvg)
    assert rel_err(got_v, ref) < 2e-2

    g = jax.jit(
        jax.grad(
            lambda x: fused_qkvg_attention(x, bias, use_mosaic_gpu=True).astype(jnp.float32).sum()
        )
    )(qkvg[0])
    assert_finite(g)


@needs_hopper
@pytest.mark.parametrize(("num_atoms", "head_dim"), [(256, 32), (2157, 32), (300, 64)])
def test_local_window_attention_matches_reference(num_atoms, head_dim):
    """Check gather-free `local_window_attention` across aligned/unaligned counts, vmap, and grad."""
    k = jax.random.split(jax.random.key(13), 5)
    heads = 4
    nw = -(-num_atoms // 32)
    q = jax.random.normal(k[0], (4, num_atoms, heads, head_dim), jnp.bfloat16)
    kk = jax.random.normal(k[1], (4, num_atoms, heads, head_dim), jnp.bfloat16)
    v = jax.random.normal(k[2], (4, num_atoms, heads, head_dim), jnp.bfloat16)
    g = jax.random.normal(k[3], (4, num_atoms, heads, head_dim), jnp.bfloat16)
    idx = jnp.arange(nw)[:, None] * 32 - 48 + jnp.arange(128)[None, :]
    valid = (idx >= 0) & (idx < num_atoms)
    bias = jax.random.normal(k[4], (heads, nw, 32, 128), jnp.bfloat16)
    bias = jnp.where(valid[None, :, None, :], bias, jnp.bfloat16(-1e9))

    assert can_use_local_window_attn(q, kk, v, g, bias)
    ref = jax.jit(lambda *a: local_window_attention(*a, use_mosaic_gpu=False))(q, kk, v, g, bias)
    got = jax.jit(lambda *a: local_window_attention(*a, use_mosaic_gpu=True))(q, kk, v, g, bias)
    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert_finite(got)
    assert rel_err(got, ref) < 2e-2

    got_v = jax.jit(
        jax.vmap(lambda q0, k0, v0, g0: local_window_attention(q0, k0, v0, g0, bias))
    )(q, kk, v, g)
    assert rel_err(got_v, ref) < 2e-2

    grad_q = jax.jit(
        jax.grad(
            lambda q0: local_window_attention(q0, kk[0], v[0], g[0], bias).astype(jnp.float32).sum()
        )
    )(q[0])
    assert_finite(grad_q)


@needs_mosaic_gpu
def test_fp8_kernels_match_reference():
    """Check Hopper FP8 `layer_norm_fp8`, `gated_projection_fp8` (standard, channel_major,
    dual_in + residual), and `fp8_matmul`."""
    k = jax.random.split(jax.random.key(91), 10)
    x = jax.random.normal(k[0], (128, 128, 256), jnp.bfloat16) * 1.5
    xb = jax.random.normal(k[1], (128, 128, 256), jnp.bfloat16) * 1.5
    w_ln = jax.random.normal(k[2], (256,), jnp.float32) * 0.2 + 1.0
    b_ln = jax.random.normal(k[3], (256,), jnp.float32) * 0.1

    assert can_use_triton_layer_norm(x)
    yq, ysc = jax.jit(lambda a: layer_norm_fp8(a, w_ln, b_ln, use_triton=True))(x)
    rq, rsc = jax.jit(lambda a: layer_norm_fp8(a, w_ln, b_ln, use_triton=False))(x)
    assert yq.dtype == jnp.float8_e4m3fn and ysc.dtype == jnp.float32
    assert rel_err(yq.astype(jnp.float32) * ysc[..., None], rq.astype(jnp.float32) * rsc[..., None]) < 5e-3

    wa = jax.random.normal(k[4], (512, 256), jnp.float32) * 0.05
    wb = jax.random.normal(k[5], (512, 256), jnp.float32) * 0.05
    ba = jax.random.normal(k[6], (512,), jnp.float32) * 0.05
    bb = jax.random.normal(k[7], (512,), jnp.float32) * 0.05
    waq, was = quantize_fp8_channel(wa)
    wbq, wbs = quantize_fp8_channel(wb)
    assert can_use_gated_fp8(yq, waq, wbq)

    got_silu = jax.jit(
        lambda *a: gated_projection_fp8(*a, ba=ba, bb=bb, mode="silu", use_mosaic_gpu=True)
    )(yq, ysc, waq, was, wbq, wbs)
    ref_silu = jax.jit(
        lambda *a: gated_projection_fp8(*a, ba=ba, bb=bb, mode="silu", use_mosaic_gpu=False)
    )(yq, ysc, waq, was, wbq, wbs)
    assert rel_err(got_silu, ref_silu) < 2e-2

    mask = jax.random.bernoulli(k[8], 0.8, (128, 128))
    got_cm = jax.jit(
        lambda *a: gated_projection_fp8(
            *a, mask=mask, mode="sigmoid", channel_major=True, use_mosaic_gpu=True
        )
    )(yq, ysc, waq, was, wbq, wbs)
    ref_cm = jax.jit(
        lambda *a: gated_projection_fp8(
            *a, mask=mask, mode="sigmoid", channel_major=True, use_mosaic_gpu=False
        )
    )(yq, ysc, waq, was, wbq, wbs)
    assert got_cm.shape == (512, 128, 128)
    assert rel_err(got_cm, ref_cm) < 2e-2

    xbq, xbsc = jax.jit(lambda a: layer_norm_fp8(a, w_ln, b_ln, use_triton=True))(xb)
    res = jax.random.normal(k[9], (128, 128, 512), jnp.bfloat16)
    got_res = jax.jit(
        lambda *a: gated_projection_fp8(
            *a[:6], xb_q=a[6], xsb=a[7], residual=a[8], mode="sigmoid", use_mosaic_gpu=True
        )
    )(yq, ysc, waq, was, wbq, wbs, xbq, xbsc, res)
    ref_res = jax.jit(
        lambda *a: gated_projection_fp8(
            *a[:6], xb_q=a[6], xsb=a[7], residual=a[8], mode="sigmoid", use_mosaic_gpu=False
        )
    )(yq, ysc, waq, was, wbq, wbs, xbq, xbsc, res)
    assert rel_err(got_res, ref_res) < 2e-2

    got_mm = jax.jit(lambda a, s: fp8_matmul(a, s, waq, was, ba))(yq, ysc)
    ref_mm = (yq.astype(jnp.float32) * ysc[..., None]) @ wa.T + ba
    assert rel_err(got_mm, ref_mm) < 1e-1
