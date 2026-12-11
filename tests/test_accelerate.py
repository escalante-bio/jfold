"""Tests for `jfold.accelerate` and lean fused replacement modules."""

import equinox as eqx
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

import jfold
from jfold.accelerate import (
    FP8Transition,
    FP8TriangleAttention,
    FP8TriangleMultiplication,
    FusedOuterProductMean,
    FusedPairWeightedAveraging,
    FusedTransition,
    FusedTriangleAttention,
    HopperTransition,
    HopperTriangleMultiplication,
    OptimizedDiffusionTransformer,
)
from jfold.blocks.diffusion import (
    AdaLN,
    ConditionedAttention,
    ConditionedTransition,
    DiffusionTransformer,
    DiffusionTransformerLayer,
)
from jfold.blocks.msa import OuterProductMean, PairWeightedAveraging, ProjectedOuterProductMean
from jfold.blocks.pairformer import (
    AttentionPairBias,
    PairformerLayer,
    PairformerStack,
    SingleUpdate,
    TriangleAttention,
    TriangleMultiplication,
)
from jfold.kernels import is_mosaic_gpu
from jfold.nn import Attention, LayerNorm, Linear, PairBias, Transition, stack

needs_mosaic_gpu = pytest.mark.skipif(
    not is_mosaic_gpu(),
    reason="Mosaic GPU acceleration tests require a Hopper (SM90) or Blackwell (SM100) GPU",
)


def _nbytes(tree) -> int:
    return sum(x.nbytes for x in jax.tree.leaves(eqx.filter(tree, eqx.is_array)))


def _lin(key, in_dim, out_dim, bias=False):
    w = jax.random.normal(key, (out_dim, in_dim), jnp.float32) * (in_dim**-0.5)
    b = (
        jax.random.normal(jax.random.fold_in(key, 1), (out_dim,), jnp.float32) * 0.05
        if bias
        else None
    )
    return Linear(w, b)


def _ln(dim, affine=True):
    return LayerNorm(
        jnp.ones(dim, jnp.float32) if affine else None,
        jnp.zeros(dim, jnp.float32) if affine else None,
    )


def test_accelerate_validation():
    from jfold.models.common import arrays

    assert "x" in arrays({"x": jnp.zeros((2,), jnp.bfloat16), "s": np.array(["a"])})
    assert "s" not in arrays({"x": jnp.zeros((2,), jnp.bfloat16), "s": np.array(["a"])})

    tr = Transition(_ln(16), _lin(jax.random.key(0), 16, 32), _lin(jax.random.key(1), 16, 32), _lin(jax.random.key(2), 32, 16))
    with pytest.raises(ValueError, match="precision"):
        jfold.accelerate(tr, precision="int4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kernels"):
        jfold.accelerate(tr, kernels="triton")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision='fp8'"):
        jfold.accelerate(tr, precision="fp8", kernels="jax")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_accelerate_jax_fusions_and_zero_weight_duplication(precision):
    """Verify `accelerate(..., kernels='jax')` produces matching outputs, finite gradients,
    and zero duplicate weight memory across all fused module types."""
    k = jax.random.split(jax.random.key(77), 30)

    # 1. Transition -> FusedTransition
    tr = Transition(_ln(64), _lin(k[0], 64, 256), _lin(k[1], 64, 256), _lin(k[2], 256, 64))
    tr_ref = tr if precision == "fp32" else jfold.autocast(tr, "bfloat16", cast_weights=True)
    tr_opt = jfold.accelerate(tr, precision=precision, kernels="jax")
    assert isinstance(tr_opt, FusedTransition)
    assert _nbytes(tr_opt) == _nbytes(tr_ref)
    x = jax.random.normal(k[3], (32, 64), jnp.float32 if precision == "fp32" else jnp.bfloat16)
    assert rel_err(eqx.filter_jit(tr_opt)(x), eqx.filter_jit(tr_ref)(x)) < 2e-2

    # 2. PairWeightedAveraging & OuterProductMean & ProjectedOuterProductMean
    pwa = PairWeightedAveraging(
        _ln(64), _lin(k[4], 64, 64), _ln(128), _lin(k[5], 128, 4), _lin(k[6], 64, 64), _lin(k[7], 64, 64), num_heads=4
    )
    pwa_ref = pwa if precision == "fp32" else jfold.autocast(pwa, "bfloat16", cast_weights=True)
    pwa_opt = jfold.accelerate(pwa, precision=precision, kernels="jax")
    assert isinstance(pwa_opt, FusedPairWeightedAveraging)
    assert _nbytes(pwa_opt) == _nbytes(pwa_ref)
    m_in = jax.random.normal(k[8], (8, 32, 64), jnp.float32 if precision == "fp32" else jnp.bfloat16) * 0.5
    z_sm = jax.random.normal(k[9], (32, 32, 128), jnp.float32 if precision == "fp32" else jnp.bfloat16) * 0.5
    mask_sm = jnp.ones((32,), bool)
    assert rel_err(eqx.filter_jit(pwa_opt)(m_in, z_sm, mask_sm), eqx.filter_jit(pwa_ref)(m_in, z_sm, mask_sm)) < 2e-2

    for opm_cls in (OuterProductMean, ProjectedOuterProductMean):
        opm = opm_cls(_ln(64), _lin(k[10], 64, 32), _lin(k[11], 64, 32), _lin(k[12], 1024, 128, bias=True))
        opm_ref = opm if precision == "fp32" else jfold.autocast(opm, "bfloat16", cast_weights=True)
        opm_opt = jfold.accelerate(opm, precision=precision, kernels="jax")
        assert isinstance(opm_opt, FusedOuterProductMean)
        assert _nbytes(opm_opt) == _nbytes(opm_ref)
        msa_m = jnp.ones((8, 32), bool)
        assert rel_err(eqx.filter_jit(opm_opt)(m_in, msa_m), eqx.filter_jit(opm_ref)(m_in, msa_m)) < 2e-2

    # 3. DiffusionTransformer -> OptimizedDiffusionTransformer (zero duplicate weights!)
    def make_layer(key):
        ks = jax.random.split(key, 15)
        adaln1 = AdaLN(_ln(64, False), _ln(64), _lin(ks[0], 64, 64, True), _lin(ks[1], 64, 64))
        adaln2 = AdaLN(_ln(64, False), _ln(64), _lin(ks[2], 64, 64, True), _lin(ks[3], 64, 64))
        a_mod = Attention(
            _lin(ks[4], 64, 64, True), _lin(ks[5], 64, 64), _lin(ks[6], 64, 64), _lin(ks[7], 64, 64), _lin(ks[8], 64, 64), num_heads=2
        )
        c_att = ConditionedAttention(adaln1, a_mod, _lin(ks[9], 64, 64, True))
        c_tr = ConditionedTransition(
            adaln2, _lin(ks[10], 64, 128), _lin(ks[11], 64, 128), None, _lin(ks[12], 128, 64), _lin(ks[13], 64, 64, True)
        )
        return DiffusionTransformerLayer(c_att, c_tr)

    dt = DiffusionTransformer(
        pair_bias=stack([PairBias(_ln(32), _lin(k[16], 32, 2)), PairBias(_ln(32), _lin(k[17], 32, 2))]),
        layers=stack([make_layer(k[18]), make_layer(k[19])]),
    )
    dt_ref = dt if precision == "fp32" else jfold.autocast(dt, "bfloat16", flash=True, cast_weights=True)
    dt_opt = jfold.accelerate(dt, precision=precision, kernels="jax")
    assert isinstance(dt_opt, OptimizedDiffusionTransformer)
    # Zero duplicate weights: total bytes match within small 1D bias padding (< 1%).
    assert _nbytes(dt_opt) <= _nbytes(dt_ref) * 1.01

    a_in = jax.random.normal(k[20], (64, 64), jnp.float32) * 0.5
    s_in = jax.random.normal(k[21], (64, 64), jnp.float32) * 0.5
    z_in = jax.random.normal(k[22], (64, 64, 32), jnp.float32) * 0.5
    tmask = jnp.arange(64) < 60
    b_ref, pm_ref, l2_ref = dt_ref.prepare_token_biases(z_in, tmask)
    b_opt, pm_opt, l2_opt = dt_opt.prepare_token_biases(z_in, tmask)
    out_ref = eqx.filter_jit(dt_ref)(a_in, s_in, b_ref, tmask, pre_masked=pm_ref, bias_is_log2e=l2_ref)
    out_opt = eqx.filter_jit(dt_opt)(a_in, s_in, b_opt, tmask, pre_masked=pm_opt, bias_is_log2e=l2_opt)
    assert_finite(out_opt)
    assert rel_err(out_opt, out_ref) < (1e-4 if precision == "fp32" else 3e-2)

    grad_a = eqx.filter_jit(
        jax.grad(lambda a: dt_opt(a, s_in, b_opt, tmask, pre_masked=pm_opt, bias_is_log2e=l2_opt).sum())
    )(a_in)
    assert_finite(grad_a)

    # 4. ESMFold2 SlidingWindowTransformer -> OptimizedSlidingWindowTransformer (already-fused SwiGLU)
    from jfold.accelerate import OptimizedSlidingWindowTransformer
    from jfold.models.esmfold2 import (
        Rope3D,
        SlidingWindowAttention,
        SlidingWindowLayer,
        SlidingWindowTransformer,
    )
    from jfold.nn import SwiGLU

    def make_sw_layer(key):
        ks = jax.random.split(key, 9)
        att = SlidingWindowAttention(
            _lin(ks[0], 64, 64),
            _lin(ks[1], 64, 64),
            _lin(ks[2], 64, 64),
            _lin(ks[3], 64, 64),
            _lin(ks[4], 64, 64),
            num_heads=2,
            half_window=16,
        )
        ffn = SwiGLU(_lin(ks[5], 64, 128), _lin(ks[6], 64, 128), _lin(ks[7], 128, 64))
        return SlidingWindowLayer(_lin(ks[8], 64, 6 * 64), att, ffn)

    rope = Rope3D(head_dim=32, spatial_pairs=4, uid_pairs=4, spatial_base=100.0, uid_base=100.0)
    swt = SlidingWindowTransformer(stack([make_sw_layer(k[23]), make_sw_layer(k[24])]), rope=rope)
    swt_ref = swt if precision == "fp32" else jfold.autocast(swt, "bfloat16", flash=True, cast_weights=True)
    swt_opt = jfold.accelerate(swt, precision=precision, kernels="jax")
    assert isinstance(swt_opt, OptimizedSlidingWindowTransformer)
    assert _nbytes(swt_opt) == _nbytes(swt_ref)
    x_sw = jax.random.normal(k[25], (64, 64), jnp.float32) * 0.5
    c_sw = jax.random.normal(k[26], (64, 64), jnp.float32) * 0.5
    pos_sw = jax.random.normal(k[27], (64, 3), jnp.float32)
    uid_sw = jnp.arange(64) // 4
    m_sw = jnp.arange(64) < 60
    r_sw = rope(pos_sw, uid_sw)
    out_sw_ref = eqx.filter_jit(lambda x, c: swt_ref(x, swt_ref.modulations(c), r_sw, m_sw))(x_sw, c_sw)
    out_sw_opt = eqx.filter_jit(lambda x, c: swt_opt(x, swt_opt.modulations(c), r_sw, m_sw))(x_sw, c_sw)
    assert_finite(out_sw_opt)
    assert rel_err(out_sw_opt, out_sw_ref) < (1e-4 if precision == "fp32" else 3e-2)


@needs_mosaic_gpu
def test_accelerate_mosaic_gpu_bf16_and_fp8_modules():
    """Verify `accelerate(..., precision='bf16'|'fp8', kernels='mosaic_gpu')` on
    Transition, TriangleMultiplication, TriangleAttention, and PairformerStack,
    including strict VRAM reduction for FP8 and autodiff for BF16."""
    k = jax.random.split(jax.random.key(91), 24)
    t_len, cz, cs, heads = 128, 128, 64, 4
    z = jax.random.normal(k[0], (t_len, t_len, cz), jnp.bfloat16) * 0.5
    s = jax.random.normal(k[1], (t_len, cs), jnp.bfloat16) * 0.5
    mask = jnp.arange(t_len) < (t_len - 5)
    pmask = mask[:, None] & mask[None, :]

    # 1. Transition
    tr = Transition(_ln(cz), _lin(k[2], cz, 4 * cz), _lin(k[3], cz, 4 * cz), _lin(k[4], 4 * cz, cz))
    tr_ref = jfold.autocast(tr, "bfloat16", cast_weights=True)
    tr_bf = jfold.accelerate(tr, precision="bf16", kernels="mosaic_gpu")
    tr_f8 = jfold.accelerate(tr, precision="fp8", kernels="mosaic_gpu")
    assert isinstance(tr_bf, HopperTransition) and isinstance(tr_f8, FP8Transition)
    assert _nbytes(tr_bf) == _nbytes(tr_ref)
    assert _nbytes(tr_f8) < _nbytes(tr_bf)
    assert rel_err(eqx.filter_jit(tr_bf)(z), eqx.filter_jit(tr_ref)(z)) < 2e-2
    assert rel_err(eqx.filter_jit(tr_f8)(z), eqx.filter_jit(tr_bf)(z)) < 1e-1

    # 2. TriangleMultiplication
    for outgoing in (True, False):
        tm = TriangleMultiplication(
            _ln(cz), _lin(k[5], cz, 2 * cz), _lin(k[6], cz, 2 * cz),
            _ln(cz), _lin(k[7], cz, cz), _lin(k[8], cz, cz), outgoing=outgoing,
        )
        tm_ref = jfold.autocast(tm, "bfloat16", cast_weights=True)
        tm_bf = jfold.accelerate(tm, precision="bf16", kernels="mosaic_gpu")
        tm_f8 = jfold.accelerate(tm, precision="fp8", kernels="mosaic_gpu")
        assert isinstance(tm_bf, HopperTriangleMultiplication)
        assert isinstance(tm_f8, FP8TriangleMultiplication)
        assert _nbytes(tm_bf) == _nbytes(tm_ref)
        assert _nbytes(tm_f8) < _nbytes(tm_bf) * 0.6  # ~50% VRAM vs BF16!
        out_ref = eqx.filter_jit(tm_ref)(z, pmask, residual=z)
        out_bf = eqx.filter_jit(tm_bf)(z, pmask, residual=z)
        out_f8 = eqx.filter_jit(tm_f8)(z, pmask, residual=z)
        assert rel_err(out_bf, out_ref) < 2e-2
        assert rel_err(out_f8, out_bf) < 1.5e-1

    # 3. TriangleAttention (row and col modes)
    att = Attention(
        _lin(k[9], cz, cz), _lin(k[10], cz, cz), _lin(k[11], cz, cz), _lin(k[12], cz, cz), _lin(k[13], cz, cz),
        num_heads=heads,
    )
    ta = TriangleAttention(_ln(cz), _lin(k[14], cz, heads), att)
    ta_ref = jfold.autocast(ta, "bfloat16", flash=True, cast_weights=True)
    ta_bf = jfold.accelerate(ta, precision="bf16", kernels="mosaic_gpu")
    ta_f8 = jfold.accelerate(ta, precision="fp8", kernels="mosaic_gpu")
    assert isinstance(ta_bf, FusedTriangleAttention) and isinstance(ta_f8, FP8TriangleAttention)
    assert _nbytes(ta_bf) == _nbytes(ta_ref)
    assert _nbytes(ta_f8) < _nbytes(ta_bf) * 0.7
    for transpose in (False, True):
        o_ref = eqx.filter_jit(lambda x, t=transpose: ta_ref(x, pmask, transpose=t))(z)
        o_bf = eqx.filter_jit(lambda x, t=transpose: ta_bf(x, pmask, transpose=t))(z)
        o_f8 = eqx.filter_jit(lambda x, t=transpose: ta_f8(x, pmask, transpose=t))(z)
        assert rel_err(o_bf, o_ref) < 5e-2
        assert rel_err(o_f8, o_bf) < 1.5e-1

    # 4. PairformerStack keeps SingleUpdate.transition as BF16 FusedTransition under FP8!
    single_att = AttentionPairBias(
        _ln(cs),
        PairBias(_ln(cz), _lin(k[15], cz, 2)),
        Attention(_lin(k[16], cs, cs), _lin(k[17], cs, cs), _lin(k[18], cs, cs), _lin(k[19], cs, cs), _lin(k[20], cs, cs), num_heads=2),
    )
    single_upd = SingleUpdate(
        single_att, Transition(_ln(cs), _lin(k[21], cs, 2 * cs), _lin(k[22], cs, 2 * cs), _lin(k[23], 2 * cs, cs))
    )
    layer = PairformerLayer(tm, tm, ta, ta, tr, single_upd)
    pf = PairformerStack(stack([layer, layer]))
    pf_ref = jfold.autocast(pf, "bfloat16", flash=True, cast_weights=True)
    pf_bf = jfold.accelerate(pf, precision="bf16", kernels="mosaic_gpu")
    pf_f8 = jfold.accelerate(pf, precision="fp8", kernels="mosaic_gpu")
    assert pf_bf.unroll == 2 and pf_f8.unroll == 2
    assert isinstance(pf_f8.layers.tri_mul_out, FP8TriangleMultiplication)
    assert isinstance(pf_f8.layers.tri_att_start, FP8TriangleAttention)
    assert isinstance(pf_f8.layers.transition_z, FP8Transition)
    assert isinstance(pf_f8.layers.single.transition, FusedTransition)
    assert _nbytes(pf_f8) < _nbytes(pf_bf)

    s_ref, z_ref = eqx.filter_jit(pf_ref)(s, z, mask)
    s_bf, z_bf = eqx.filter_jit(pf_bf)(s, z, mask)
    s_f8, z_f8 = eqx.filter_jit(pf_f8)(s, z, mask)
    assert_finite((s_bf, z_bf, s_f8, z_f8))
    assert rel_err(s_bf, s_ref) < 5e-2
    assert rel_err(z_bf, z_ref) < 5e-2
    assert rel_err(z_f8, z_bf) < 2e-1

    # Verify BF16 accelerated PairformerStack is differentiable (for gradient-based design).
    gs, gz = eqx.filter_jit(
        jax.grad(
            lambda s0, z0: sum(x.astype(jnp.float32).sum() for x in pf_bf(s0, z0, mask)),
            argnums=(0, 1),
        )
    )(s, z)
    assert_finite((gs, gz))

    # 5. Accelerated ESMC (flash=True + FusedTransition) under vmap + grad (batched design).
    from jfold.models.esmfold2 import ESMC, ESMCLayer

    def make_esmc_layer(key):
        ks = jax.random.split(key, 7)
        return ESMCLayer(
            norm=_ln(64),
            linear_q=_lin(ks[0], 64, 64),
            linear_k=_lin(ks[1], 64, 64),
            linear_v=_lin(ks[2], 64, 64),
            norm_q=_ln(64),
            norm_k=_ln(64),
            linear_o=_lin(ks[3], 64, 64),
            transition=Transition(_ln(64), _lin(ks[4], 64, 128), _lin(ks[5], 64, 128), _lin(ks[6], 128, 64)),
            num_heads=4,
            residual_scale=1.0,
        )

    esmc = ESMC(
        embed=_lin(k[0], 64, 64),
        layers=stack([make_esmc_layer(k[1]), make_esmc_layer(k[2])]),
        norm=_ln(64),
    )
    esmc_acc = jfold.accelerate(esmc, precision="bf16")
    assert esmc_acc.flash is True
    assert isinstance(esmc_acc.layers.transition, FusedTransition)
    toks = jax.nn.softmax(jax.random.normal(k[3], (4, 72, 64)), axis=-1)
    seq_id = jnp.zeros((72,), jnp.int32)
    tok_mask = jnp.ones((72,), bool)
    g_esmc = eqx.filter_jit(
        jax.vmap(
            jax.grad(lambda t: esmc_acc(t, seq_id, tok_mask).astype(jnp.float32).sum())
        )
    )(toks)
    assert_finite(g_esmc)
