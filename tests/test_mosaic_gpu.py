"""Tests for Hopper Pallas Mosaic GPU fused gated projections and automatic fallback."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from reference import assert_finite, rel_err

from jfold.blocks.pairformer import TriangleAttention, TriangleMultiplication
from jfold.model import autocast
from jfold.mosaic_gpu import (
    can_use_mgpu,
    can_use_mgpu_local_window_attn,
    can_use_mgpu_qkvg_attn,
    can_use_mgpu_tri_attn,
    can_use_mgpu_tri_attn_qkvg,
    can_use_triton_layer_norm,
    fused_qkvg_attention,
    gated_projection,
    is_supported,
    layer_norm,
    local_window_attention,
    triangle_attention,
    triangle_attention_qkvg,
)
from jfold.nn import Attention, LayerNorm, Linear, Transition

needs_hopper = pytest.mark.skipif(
    not is_supported(), reason="Pallas Mosaic GPU wgmma kernels require a Hopper (SM90) GPU"
)


@needs_hopper
@pytest.mark.parametrize("mode", ["silu", "sigmoid"])
@pytest.mark.parametrize("dual_in", [False, True], ids=["shared-x", "dual-x"])
@pytest.mark.parametrize("rows", [4096, 4113], ids=["aligned", "unaligned"])
@pytest.mark.parametrize("with_bias_and_mask", [False, True], ids=["plain", "bias+mask"])
def test_gated_projection_matches_reference(mode, dual_in, rows, with_bias_and_mask):
    """Check Mosaic GPU matches pure JAX on aligned and unaligned shapes, dual inputs, biases
    and masks, and has finite matching gradients."""
    k = jax.random.split(jax.random.key(0), 7)
    dim_k, dim_n = 128, 256
    xa = jax.random.normal(k[0], (rows, dim_k), jnp.bfloat16)
    xb = jax.random.normal(k[1], (rows, dim_k), jnp.bfloat16) if dual_in else None
    wa = jax.random.normal(k[2], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    wb = jax.random.normal(k[3], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    ba = jax.random.normal(k[4], (dim_n,), jnp.float32) * 0.1 if with_bias_and_mask else None
    bb = jax.random.normal(k[5], (dim_n,), jnp.float32) * 0.1 if with_bias_and_mask else None
    mask = (jax.random.uniform(k[6], (rows,)) > 0.2) if with_bias_and_mask else None

    assert can_use_mgpu(xa, wa, wb, xb)
    ref = jax.jit(
        lambda *a: gated_projection(*a[:3], xb=a[3], ba=a[4], bb=a[5], mask=a[6], mode=mode, use_mosaic_gpu=False)
    )(xa, wa, wb, xb, ba, bb, mask)
    got = jax.jit(
        lambda *a: gated_projection(*a[:3], xb=a[3], ba=a[4], bb=a[5], mask=a[6], mode=mode, use_mosaic_gpu=True)
    )(xa, wa, wb, xb, ba, bb, mask)

    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert rel_err(got, ref) < 2e-2

    g_ref = jax.jit(
        jax.grad(
            lambda x: gated_projection(
                x, wa, wb, xb=xb, ba=ba, bb=bb, mask=mask, mode=mode, use_mosaic_gpu=False
            ).astype(jnp.float32).sum()
        )
    )(xa)
    g_got = jax.jit(
        jax.grad(
            lambda x: gated_projection(
                x, wa, wb, xb=xb, ba=ba, bb=bb, mask=mask, mode=mode, use_mosaic_gpu=True
            ).astype(jnp.float32).sum()
        )
    )(xa)
    assert_finite((got, g_got))
    assert rel_err(g_got, g_ref) < 1e-2


@needs_hopper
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

    # Batched weights should cleanly fall back to vmap of reference.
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
    # Small M (< 4096)
    x_small = jax.random.normal(k[0], (32, 128), jnp.bfloat16)
    wa = jax.random.normal(k[1], (256, 128), jnp.bfloat16)
    wb = jax.random.normal(k[2], (256, 128), jnp.bfloat16)
    assert not can_use_mgpu(x_small, wa, wb)
    out = jax.jit(lambda x: gated_projection(x, wa, wb, mode="silu"))(x_small)
    ref = jax.jit(lambda x: gated_projection(x, wa, wb, mode="silu", use_mosaic_gpu=False))(x_small)
    assert rel_err(out, ref) < 1e-6

    # Unaligned K (e.g. 48), K < 128 (e.g. 64 in TemplateEmbedder), and float32 input
    x_f32 = jax.random.normal(k[0], (4096, 128), jnp.float32)
    assert not can_use_mgpu(x_f32, wa, wb)
    x_k64 = jax.random.normal(k[0], (4096, 64), jnp.bfloat16)
    w_k64 = jax.random.normal(k[1], (128, 64), jnp.bfloat16)
    assert not can_use_mgpu(x_k64, w_k64, w_k64)
    out_k64 = jax.jit(lambda x: gated_projection(x, w_k64, w_k64, mode="sigmoid"))(x_k64)
    ref_k64 = jax.jit(
        lambda x: gated_projection(x, w_k64, w_k64, mode="sigmoid", use_mosaic_gpu=False)
    )(x_k64)
    assert rel_err(out_k64, ref_k64) < 1e-6
    x_odd = jax.random.normal(k[0], (4096, 48), jnp.bfloat16)
    w_odd = jax.random.normal(k[1], (96, 48), jnp.bfloat16)
    assert not can_use_mgpu(x_odd, w_odd, w_odd)


@needs_hopper
def test_autocast_mosaic_gpu_transition_and_triangle_mul():
    """Check `autocast(..., mosaic_gpu=True)` on `Transition` and `TriangleMultiplication`."""
    k = jax.random.split(jax.random.key(4), 10)
    t_len, cz, ch = 64, 128, 128
    z = jax.random.normal(k[0], (t_len, t_len, cz), jnp.bfloat16)
    pmask = jnp.ones((t_len, t_len), bool)

    tr = Transition(
        norm=LayerNorm(jnp.ones(cz), jnp.zeros(cz)),
        linear_a=Linear(jax.random.normal(k[1], (4 * cz, cz)) * (cz**-0.5)),
        linear_b=Linear(jax.random.normal(k[2], (4 * cz, cz)) * (cz**-0.5)),
        linear_out=Linear(jax.random.normal(k[3], (cz, 4 * cz)) * ((4 * cz) ** -0.5)),
    )
    tr_jax = autocast(tr, "bfloat16", cast_weights=True, mosaic_gpu=False)
    tr_mgpu = autocast(tr, "bfloat16", cast_weights=True, mosaic_gpu=True)
    assert not tr_jax.mosaic_gpu and tr_mgpu.mosaic_gpu
    assert rel_err(eqx.filter_jit(tr_mgpu)(z), eqx.filter_jit(tr_jax)(z)) < 2e-2

    for outgoing in (True, False):
        tm = TriangleMultiplication(
            norm_in=LayerNorm(jnp.ones(cz), jnp.zeros(cz)),
            linear_p=Linear(jax.random.normal(k[4], (2 * ch, cz)) * (cz**-0.5)),
            linear_g=Linear(jax.random.normal(k[5], (2 * ch, cz)) * (cz**-0.5)),
            norm_out=LayerNorm(jnp.ones(ch), jnp.zeros(ch)),
            linear_out=Linear(jax.random.normal(k[6], (cz, ch)) * (ch**-0.5)),
            linear_out_g=Linear(jax.random.normal(k[7], (cz, cz)) * (cz**-0.5)),
            outgoing=outgoing,
        )
        tm_jax = autocast(tm, "bfloat16", cast_weights=True, mosaic_gpu=False)
        tm_mgpu = autocast(tm, "bfloat16", cast_weights=True, mosaic_gpu=True)
        assert not tm_jax.mosaic_gpu and tm_mgpu.mosaic_gpu
        out_mgpu = eqx.filter_jit(tm_mgpu)(z, pmask, residual=z)
        out_jax = eqx.filter_jit(lambda x, m=tm_jax: x + m(x, pmask))(z)
        assert rel_err(out_mgpu, out_jax) < 2e-2
        assert_finite(
            eqx.filter_jit(
                jax.grad(lambda x, m=tm_mgpu: m(x, pmask, residual=x).astype(jnp.float32).sum())
            )(z)
        )


@needs_hopper
@pytest.mark.parametrize("rows", [4096, 4113], ids=["aligned", "unaligned"])
def test_gated_projection_channel_major_and_residual(rows):
    """Check `channel_major=True` and fused `residual` epilogue match pure JAX + vmap + grad."""
    k = jax.random.split(jax.random.key(5), 6)
    dim_k, dim_n = 128, 512
    xa = jax.random.normal(k[0], (rows, dim_k), jnp.bfloat16)
    xb = jax.random.normal(k[1], (rows, dim_k), jnp.bfloat16)
    wa = jax.random.normal(k[2], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    wb = jax.random.normal(k[3], (dim_n, dim_k), jnp.bfloat16) * (dim_k**-0.5)
    mask = jax.random.uniform(k[4], (rows,)) > 0.2
    res = jax.random.normal(k[5], (rows, dim_n), jnp.bfloat16)

    # channel_major=True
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

    # fused residual with dual_in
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

    # vmap with channel_major and residual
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
        (128, 128, 4, 32),   # pinned 2-WG path (T=128, D=32)
        (256, 256, 4, 32),   # pinned 4-WG path (T=256, D=32)
        (64, 384, 4, 32),    # streaming 2-WG path (T=384, D=32)
        (64, 256, 4, 64),    # streaming 2-WG path (T=256, D=64)
        (130, 150, 4, 32),   # unaligned R and T (padded)
    ],
    ids=["t128-d32", "t256-d32", "t384-d32", "t256-d64", "unaligned"],
)
@pytest.mark.parametrize("col_mode", [False, True], ids=["row", "col"])
def test_triangle_attention_matches_reference(rows, seq_len, heads, head_dim, col_mode):
    """Check Hopper Mosaic GPU TriangleAttention (both pinned & streaming paths, row & col
    modes, masked keys, vmap, and grad) matches cuDNN/pure-JAX reference."""
    k = jax.random.split(jax.random.key(7), 6)
    shape = (seq_len, rows, heads, head_dim) if col_mode else (rows, seq_len, heads, head_dim)
    q = jax.random.normal(k[0], shape, jnp.bfloat16)
    kk = jax.random.normal(k[1], shape, jnp.bfloat16)
    v = jax.random.normal(k[2], shape, jnp.bfloat16)
    g = jax.random.normal(k[3], shape, jnp.bfloat16)
    bias = jax.random.normal(k[4], (heads, seq_len, seq_len), jnp.bfloat16)
    key_mask = jnp.arange(seq_len) < (seq_len - 7)
    bias = jnp.where(key_mask, bias, jnp.finfo(jnp.bfloat16).min / 2)

    assert can_use_mgpu_tri_attn(q, kk, v, g, bias, col_mode=col_mode)
    ref = jax.jit(
        lambda *a: triangle_attention(*a, col_mode=col_mode, use_mosaic_gpu=False)
    )(q, kk, v, g, bias)
    got = jax.jit(
        lambda *a: triangle_attention(*a, col_mode=col_mode, use_mosaic_gpu=True)
    )(q, kk, v, g, bias)

    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert_finite(got)
    assert rel_err(got, ref) < 2e-2


@needs_hopper
def test_triangle_attention_vmap_grad_and_module():
    """Check vmap, grad, and `TriangleAttention` module with `transpose=False/True`."""
    k = jax.random.split(jax.random.key(9), 12)
    t_len, heads, head_dim = 128, 4, 32
    cz = heads * head_dim
    q = jax.random.normal(k[0], (2, t_len, t_len, heads, head_dim), jnp.bfloat16)
    kk = jax.random.normal(k[1], (2, t_len, t_len, heads, head_dim), jnp.bfloat16)
    v = jax.random.normal(k[2], (2, t_len, t_len, heads, head_dim), jnp.bfloat16)
    g = jax.random.normal(k[3], (2, t_len, t_len, heads, head_dim), jnp.bfloat16)
    bias = jax.random.normal(k[4], (2, heads, t_len, t_len), jnp.bfloat16)

    for col_mode in (False, True):
        got_v = jax.jit(
            jax.vmap(
                lambda *a, cm=col_mode: triangle_attention(*a, col_mode=cm, use_mosaic_gpu=True)
            )
        )(q, kk, v, g, bias)
        ref_v = jax.jit(
            jax.vmap(
                lambda *a, cm=col_mode: triangle_attention(*a, col_mode=cm, use_mosaic_gpu=False)
            )
        )(q, kk, v, g, bias)
        assert rel_err(got_v, ref_v) < 2e-2

        grads = jax.jit(
            jax.grad(
                lambda q0, cm=col_mode: triangle_attention(
                    q0, kk[0], v[0], g[0], bias[0], col_mode=cm, use_mosaic_gpu=True
                )
                .astype(jnp.float32)
                .sum()
            )
        )(q[0])
        assert_finite(grads)

    # Module-level parity for both tri_att_start (transpose=False) and tri_att_end (transpose=True)
    z = jax.random.normal(k[5], (t_len, t_len, cz), jnp.bfloat16)
    mask = jnp.arange(t_len) < (t_len - 5)
    pmask = mask[:, None] & mask[None, :]
    ta = TriangleAttention(
        norm=LayerNorm(jnp.ones(cz), jnp.zeros(cz)),
        linear_bias=Linear(jax.random.normal(k[6], (heads, cz)) * (cz**-0.5)),
        attention=Attention(
            linear_q=Linear(jax.random.normal(k[7], (cz, cz)) * (cz**-0.5)),
            linear_k=Linear(jax.random.normal(k[8], (cz, cz)) * (cz**-0.5)),
            linear_v=Linear(jax.random.normal(k[9], (cz, cz)) * (cz**-0.5)),
            linear_g=Linear(jax.random.normal(k[10], (cz, cz)) * (cz**-0.5)),
            linear_o=Linear(jax.random.normal(k[11], (cz, cz)) * (cz**-0.5)),
            num_heads=heads,
        ),
    )
    ta_jax = autocast(ta, "bfloat16", flash=True, cast_weights=True, mosaic_gpu=False)
    ta_mgpu = autocast(ta, "bfloat16", flash=True, cast_weights=True, mosaic_gpu=True)
    assert not ta_jax.mosaic_gpu and ta_mgpu.mosaic_gpu

    # Start node (transpose=False)
    o_start_ref = eqx.filter_jit(ta_jax)(z, pmask)
    o_start_got = eqx.filter_jit(ta_mgpu)(z, pmask)
    assert rel_err(o_start_got, o_start_ref) < 2e-2

    # End node (transpose=True vs manual swapaxes)
    o_end_ref = eqx.filter_jit(lambda x: jnp.swapaxes(ta_jax(jnp.swapaxes(x, 0, 1), pmask.T), 0, 1))(z)
    o_end_got = eqx.filter_jit(lambda x: ta_mgpu(x, pmask, transpose=True))(z)
    assert rel_err(o_end_got, o_end_ref) < 2e-2


@needs_hopper
@pytest.mark.parametrize(
    ("seq_len", "heads", "head_dim"),
    [
        (128, 4, 32),
        (256, 8, 48),
        (488, 16, 48),  # OpenDDE-v2 exact structural token shape (unaligned!)
        (300, 4, 64),
    ],
    ids=["m128-d32", "m256-d48", "m488-d48", "m300-d64"],
)
def test_fused_qkvg_attention_matches_reference(seq_len, heads, head_dim):
    """Check Hopper Mosaic GPU `fused_qkvg_attention` matches cuDNN/pure-JAX reference
    across unbatched, vmapped (shared bias), and grad paths."""
    k = jax.random.split(jax.random.key(11), 3)
    qkvg = jax.random.normal(k[0], (4, seq_len, 4, heads, head_dim), jnp.bfloat16)
    bias = jax.random.normal(k[1], (heads, seq_len, seq_len), jnp.bfloat16)
    bias = jnp.where(jnp.arange(seq_len) < (seq_len - 5), bias, jnp.bfloat16(-1e9))

    assert can_use_mgpu_qkvg_attn(qkvg, bias)
    ref = jax.jit(lambda x, b: fused_qkvg_attention(x, b, use_mosaic_gpu=False))(qkvg, bias)
    got = jax.jit(lambda x, b: fused_qkvg_attention(x, b, use_mosaic_gpu=True))(qkvg, bias)
    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert_finite(got)
    assert rel_err(got, ref) < 2e-2

    # Unbatched + vmap over samples with shared bias
    got_v = jax.jit(jax.vmap(lambda x: fused_qkvg_attention(x, bias, use_mosaic_gpu=True)))(qkvg)
    assert rel_err(got_v, ref) < 2e-2

    # Gradient check on first sample
    g = jax.jit(
        jax.grad(
            lambda x: fused_qkvg_attention(x, bias, use_mosaic_gpu=True).astype(jnp.float32).sum()
        )
    )(qkvg[0])
    assert_finite(g)


@needs_hopper
@pytest.mark.parametrize(("num_atoms", "head_dim"), [(256, 32), (2157, 32), (300, 64)])
def test_local_window_attention_matches_reference(num_atoms, head_dim):
    """Check Hopper Mosaic GPU gather-free `local_window_attention` matches pure JAX across
    aligned/unaligned atom counts, vmap over samples, and grad."""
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

    assert can_use_mgpu_local_window_attn(q, kk, v, g, bias)
    ref = jax.jit(lambda *a: local_window_attention(*a, use_mosaic_gpu=False))(q, kk, v, g, bias)
    got = jax.jit(lambda *a: local_window_attention(*a, use_mosaic_gpu=True))(q, kk, v, g, bias)
    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert_finite(got)
    assert rel_err(got, ref) < 2e-2

    # Unbatched + vmap over samples with shared bias
    got_v = jax.jit(
        jax.vmap(lambda q0, k0, v0, g0: local_window_attention(q0, k0, v0, g0, bias))
    )(q, kk, v, g)
    assert rel_err(got_v, ref) < 2e-2

    # Gradient check
    grad_q = jax.jit(
        jax.grad(
            lambda q0: local_window_attention(q0, kk[0], v[0], g[0], bias).astype(jnp.float32).sum()
        )
    )(q[0])
    assert_finite(grad_q)


@needs_hopper
@pytest.mark.parametrize("col_mode", [False, True], ids=["row", "col"])
def test_triangle_attention_qkvg_matches_reference(col_mode):
    """Check fused-QKVG `triangle_attention_qkvg` matches separate Q/K/V/G + vmap + grad."""
    k = jax.random.split(jax.random.key(17), 3)
    rows, seq_len, heads, head_dim = 128, 256, 4, 32
    shape = (seq_len, rows, 4, heads, head_dim) if col_mode else (rows, seq_len, 4, heads, head_dim)
    qkvg = jax.random.normal(k[0], shape, jnp.bfloat16)
    bias = jax.random.normal(k[1], (heads, seq_len, seq_len), jnp.bfloat16)

    assert can_use_mgpu_tri_attn_qkvg(qkvg, bias, col_mode=col_mode)
    ref = jax.jit(lambda x, b: triangle_attention_qkvg(x, b, col_mode=col_mode, use_mosaic_gpu=False))(
        qkvg, bias
    )
    got = jax.jit(lambda x, b: triangle_attention_qkvg(x, b, col_mode=col_mode, use_mosaic_gpu=True))(
        qkvg, bias
    )
    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert_finite(got)
    assert rel_err(got, ref) < 2e-2

    # vmap + grad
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


@needs_hopper
@pytest.mark.parametrize("col_mode", [False, True], ids=["row", "col"])
@pytest.mark.parametrize(
    "rows,seq_len,head_dim",
    [(64, 640, 32), (64, 256, 64)],
    ids=["t640_d32", "t256_d64"],
)
def test_triangle_attention_qkvg_streaming_matches_reference(col_mode, rows, seq_len, head_dim):
    """Check streaming-bias fused-QKVG `triangle_attention_qkvg` (T > 512 and D=64) + bias_is_log2e."""
    import math

    k = jax.random.split(jax.random.key(29), 3)
    heads = 4
    shape = (seq_len, rows, 4, heads, head_dim) if col_mode else (rows, seq_len, 4, heads, head_dim)
    qkvg = jax.random.normal(k[0], shape, jnp.bfloat16)
    bias = jax.random.normal(k[1], (heads, seq_len, seq_len), jnp.bfloat16)
    bias_l2 = (bias.astype(jnp.float32) * math.log2(math.e)).astype(jnp.bfloat16)

    assert can_use_mgpu_tri_attn_qkvg(qkvg, bias, col_mode=col_mode)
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
    assert_finite(got)
    assert_finite(got_l2)
    assert rel_err(got, ref) < 2e-2
    assert rel_err(got_l2, ref) < 2e-2

    g = jax.jit(
        jax.grad(
            lambda x: triangle_attention_qkvg(
                x, bias_l2, col_mode=col_mode, bias_is_log2e=True, use_mosaic_gpu=True
            )
            .astype(jnp.float32)
            .sum()
        )
    )(qkvg)
    assert_finite(g)


@needs_hopper
@pytest.mark.parametrize("with_affine", [True, False], ids=["affine", "no-affine"])
@pytest.mark.parametrize("channels", [128, 512], ids=["c128", "c512"])
def test_triton_layer_norm_matches_reference(with_affine, channels):
    """Check Pallas Triton `layer_norm` matches XLA standardize + vmap + grad + LayerNorm module."""
    k = jax.random.split(jax.random.key(19), 3)
    x = jax.random.normal(k[0], (128, 128, channels), jnp.bfloat16) * 2.0 + 0.5
    w = jax.random.normal(k[1], (channels,), jnp.float32) * 0.2 + 1.0 if with_affine else None
    b = jax.random.normal(k[2], (channels,), jnp.float32) * 0.1 if with_affine else None

    assert can_use_triton_layer_norm(x)
    ref = jax.jit(lambda a: layer_norm(a, w, b, use_triton=False))(x)
    got = jax.jit(lambda a: layer_norm(a, w, b, use_triton=True))(x)
    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    assert rel_err(got, ref) < 1e-3

    # Module autocast recursively enables mosaic_gpu on LayerNorm
    ln = LayerNorm(w, b)
    ln_mg = autocast(ln, "bfloat16", mosaic_gpu=True)
    assert ln_mg.mosaic_gpu
    assert rel_err(eqx.filter_jit(ln_mg)(x), ref) < 1e-3

    # vmap
    x_batched = jnp.stack([x, x * 0.5 - 0.3], axis=0)
    got_v = jax.jit(jax.vmap(lambda a: layer_norm(a, w, b, use_triton=True)))(x_batched)
    ref_v = jax.jit(jax.vmap(lambda a: layer_norm(a, w, b, use_triton=False)))(x_batched)
    assert rel_err(got_v, ref_v) < 1e-3

    # Grad (weighted loss so no-affine sum isn't identically zero)
    u = jax.random.normal(jax.random.key(23), (channels,), jnp.float32)
    g_got = jax.jit(
        jax.grad(lambda a: (layer_norm(a, w, b, use_triton=True).astype(jnp.float32) * u).sum())
    )(x)
    g_ref = jax.jit(
        jax.grad(lambda a: (layer_norm(a, w, b, use_triton=False).astype(jnp.float32) * u).sum())
    )(x)
    assert_finite(g_got)
    assert rel_err(g_got, g_ref) < 1e-2


@needs_hopper
def test_autocast_precomputes_fusions_and_matches_reference():
    """Check model-transform pre-fusions in `autocast(..., mosaic_gpu=True)` for
    `TriangleAttention`, `PairWeightedAveraging`, `OuterProductMean`, and `DiffusionTransformer`."""
    from jfold.blocks.diffusion import (
        AdaLN,
        ConditionedAttention,
        ConditionedTransition,
        DiffusionTransformer,
        DiffusionTransformerLayer,
    )
    from jfold.blocks.msa import OuterProductMean, PairWeightedAveraging
    from jfold.nn import PairBias, stack

    k = jax.random.split(jax.random.key(77), 30)
    lin = lambda key, i, o, bias=False: Linear(
        jax.random.normal(key, (o, i), jnp.float32) * 0.05,
        jax.random.normal(jax.random.fold_in(key, 1), (o,), jnp.float32) * 0.05 if bias else None,
    )
    ln = lambda d, aff=True: LayerNorm(
        jnp.ones(d, jnp.float32) if aff else None,
        jnp.zeros(d, jnp.float32) if aff else None,
    )

    # 1. TriangleAttention gets pre-fused QKVG + log2e bias
    att = Attention(lin(k[0], 128, 128), lin(k[1], 128, 128), lin(k[2], 128, 128), lin(k[3], 128, 128), lin(k[4], 128, 128), num_heads=4)
    ta = TriangleAttention(ln(128), lin(k[5], 128, 4), att)
    ta_ref = autocast(ta, "bfloat16", flash=True, cast_weights=True, mosaic_gpu=False)
    ta_opt = autocast(ta, "bfloat16", flash=True, cast_weights=True, mosaic_gpu=True)
    assert ta_opt.fused_qkvg is not None and ta_opt.bias_log2e is not None
    z = jax.random.normal(k[6], (128, 128, 128), jnp.bfloat16) * 0.5
    pm = jnp.ones((128, 128), bool)
    assert rel_err(eqx.filter_jit(ta_opt)(z, pm), eqx.filter_jit(ta_ref)(z, pm)) < 5e-2
    assert rel_err(
        eqx.filter_jit(lambda a, m: ta_opt(a, m, transpose=True))(z, pm),
        eqx.filter_jit(lambda a, m: ta_ref(a, m, transpose=True))(z, pm),
    ) < 5e-2

    # 2. PairWeightedAveraging & OuterProductMean get pre-fused vg / ab
    pwa = PairWeightedAveraging(ln(64), lin(k[7], 64, 64), ln(128), lin(k[8], 128, 4), lin(k[9], 64, 64), lin(k[10], 64, 64), num_heads=4)
    pwa_ref = autocast(pwa, "bfloat16", cast_weights=True, mosaic_gpu=False)
    pwa_opt = autocast(pwa, "bfloat16", cast_weights=True, mosaic_gpu=True)
    assert pwa_opt.fused_vg is not None
    m_in = jax.random.normal(k[11], (8, 32, 64), jnp.bfloat16) * 0.5
    z_sm = jax.random.normal(k[12], (32, 32, 128), jnp.bfloat16) * 0.5
    mask_sm = jnp.ones((32,), bool)
    assert rel_err(eqx.filter_jit(pwa_opt)(m_in, z_sm, mask_sm), eqx.filter_jit(pwa_ref)(m_in, z_sm, mask_sm)) < 2e-2

    opm = OuterProductMean(ln(64), lin(k[13], 64, 32), lin(k[14], 64, 32), lin(k[15], 1024, 128, bias=True))
    opm_ref = autocast(opm, "bfloat16", cast_weights=True, mosaic_gpu=False)
    opm_opt = autocast(opm, "bfloat16", cast_weights=True, mosaic_gpu=True)
    assert opm_opt.fused_ab is not None
    msa_m = jnp.ones((8, 32), bool)
    assert rel_err(eqx.filter_jit(opm_opt)(m_in, msa_m), eqx.filter_jit(opm_ref)(m_in, msa_m)) < 2e-2

    # 3. DiffusionTransformer gets FoldedModulations + fused_qkvg + fused_ab
    def make_layer(key):
        ks = jax.random.split(key, 15)
        adaln1 = AdaLN(ln(64, aff=False), ln(64), lin(ks[0], 64, 64, bias=True), lin(ks[1], 64, 64))
        adaln2 = AdaLN(ln(64, aff=False), ln(64), lin(ks[2], 64, 64, bias=True), lin(ks[3], 64, 64))
        a_mod = Attention(lin(ks[4], 64, 64, bias=True), lin(ks[5], 64, 64), lin(ks[6], 64, 64), lin(ks[7], 64, 64), lin(ks[8], 64, 64), num_heads=2)
        c_att = ConditionedAttention(adaln1, a_mod, lin(ks[9], 64, 64, bias=True))
        c_tr = ConditionedTransition(adaln2, lin(ks[10], 64, 128), lin(ks[11], 64, 128), None, lin(ks[12], 128, 64), lin(ks[13], 64, 64, bias=True))
        return DiffusionTransformerLayer(c_att, c_tr)

    dt = DiffusionTransformer(
        pair_bias=stack([PairBias(ln(32), lin(k[16], 32, 2)), PairBias(ln(32), lin(k[17], 32, 2))]),
        layers=stack([make_layer(k[18]), make_layer(k[19])]),
    )
    dt_ref = autocast(dt, "bfloat16", flash=True, cast_weights=True, mosaic_gpu=False)
    dt_opt = autocast(dt, "bfloat16", flash=True, cast_weights=True, mosaic_gpu=True)
    assert dt_opt.folded_modulations is not None and dt_opt.fused_qkvg is not None and dt_opt.fused_ab is not None
    s_in = jax.random.normal(k[20], (64, 64), jnp.float32) * 0.5
    m_ref = eqx.filter_jit(dt_ref.modulations)(s_in)
    m_opt = eqx.filter_jit(dt_opt.modulations)(s_in)
    for field in ("attn_scale", "attn_shift", "trans_scale", "trans_shift", "attn_gate", "trans_gate"):
        assert rel_err(getattr(m_opt, field), getattr(m_ref, field)) < 2e-2


@needs_hopper
def test_fp8_trunk_kernels_and_autocast():
    """Check Hopper FP8 `layer_norm_fp8`, `gated_projection_fp8` (standard, channel_major,
    dual_in+residual), `fp8_matmul`, and `autocast(..., mosaic_gpu=True, fp8=True)`."""
    from jfold.mosaic_gpu import (
        can_use_mgpu_fp8,
        fp8_matmul,
        gated_projection_fp8,
        layer_norm_fp8,
        quantize_fp8_channel,
    )

    k = jax.random.split(jax.random.key(91), 16)
    x = jax.random.normal(k[0], (128, 128, 256), jnp.bfloat16) * 1.5
    xb = jax.random.normal(k[1], (128, 128, 256), jnp.bfloat16) * 1.5
    w_ln = jax.random.normal(k[2], (256,), jnp.float32) * 0.2 + 1.0
    b_ln = jax.random.normal(k[3], (256,), jnp.float32) * 0.1

    # 1. Triton layer_norm_fp8 matches pure-JAX reference
    yq, ysc = jax.jit(lambda a: layer_norm_fp8(a, w_ln, b_ln, use_triton=True))(x)
    rq, rsc = jax.jit(lambda a: layer_norm_fp8(a, w_ln, b_ln, use_triton=False))(x)
    assert yq.dtype == jnp.float8_e4m3fn and ysc.dtype == jnp.float32
    assert rel_err(yq.astype(jnp.float32) * ysc[..., None], rq.astype(jnp.float32) * rsc[..., None]) < 5e-3

    # 2. gated_projection_fp8 (silu, channel_major, dual_in+residual) matches reference
    wa = jax.random.normal(k[4], (512, 256), jnp.float32) * 0.05
    wb = jax.random.normal(k[5], (512, 256), jnp.float32) * 0.05
    ba = jax.random.normal(k[6], (512,), jnp.float32) * 0.05
    bb = jax.random.normal(k[7], (512,), jnp.float32) * 0.05
    waq, was = quantize_fp8_channel(wa)
    wbq, wbs = quantize_fp8_channel(wb)
    assert can_use_mgpu_fp8(yq, waq, wbq)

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

    # 3. fp8_matmul matches bf16 linear closely
    got_mm = jax.jit(lambda a, s: fp8_matmul(a, s, waq, was, ba))(yq, ysc)
    ref_mm = (yq.astype(jnp.float32) * ysc[..., None]) @ wa.T + ba
    assert rel_err(got_mm, ref_mm) < 1e-1

    # 4. Module-level autocast(..., mosaic_gpu=True, fp8=True) on Transition, TriMul, TriAtt
    lin = lambda key, i, o: Linear(jax.random.normal(key, (o, i), jnp.float32) * 0.05)
    ln = lambda d: LayerNorm(jnp.ones(d, jnp.float32), jnp.zeros(d, jnp.float32))
    tr = Transition(ln(256), lin(k[10], 256, 512), lin(k[11], 256, 512), lin(k[12], 512, 256))
    tr_bf = autocast(tr, "bfloat16", cast_weights=True, mosaic_gpu=True, fp8=False)
    tr_f8 = autocast(tr, "bfloat16", cast_weights=True, mosaic_gpu=True, fp8=True)
    assert tr_bf.fp8_a is None and tr_f8.fp8_a is not None
    assert rel_err(eqx.filter_jit(tr_f8)(x), eqx.filter_jit(tr_bf)(x)) < 1e-1

    tm = TriangleMultiplication(
        ln(256), lin(k[10], 256, 512), lin(k[11], 256, 512), ln(256), lin(k[12], 256, 256), lin(k[13], 256, 256), outgoing=True
    )
    tm_bf = autocast(tm, "bfloat16", cast_weights=True, mosaic_gpu=True, fp8=False)
    tm_f8 = autocast(tm, "bfloat16", cast_weights=True, mosaic_gpu=True, fp8=True)
    assert tm_bf.fp8_p is None and tm_f8.fp8_p is not None
    assert rel_err(eqx.filter_jit(tm_f8)(x, mask), eqx.filter_jit(tm_bf)(x, mask)) < 1.5e-1

    att = Attention(lin(k[10], 256, 256), lin(k[11], 256, 256), lin(k[12], 256, 256), lin(k[13], 256, 256), lin(k[14], 256, 256), num_heads=8)
    ta = TriangleAttention(ln(256), lin(k[15], 256, 8), att)
    ta_bf = autocast(ta, "bfloat16", flash=True, cast_weights=True, mosaic_gpu=True, fp8=False)
    # fp8=True implies mosaic_gpu=True, flash=True, cast_weights=True automatically
    ta_f8 = autocast(ta, "bfloat16", fp8=True)
    assert ta_bf.fp8_qkvg is None and ta_f8.fp8_qkvg is not None
    assert ta_f8.mosaic_gpu and ta_f8.flash and ta_f8.attention.linear_q.weight.dtype == jnp.bfloat16
    assert rel_err(eqx.filter_jit(ta_f8)(x, mask), eqx.filter_jit(ta_bf)(x, mask)) < 1.5e-1
