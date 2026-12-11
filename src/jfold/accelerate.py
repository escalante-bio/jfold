"""Functional model acceleration transforms and `jfold.accelerate`.

Transforms a loaded `jfold` model (or submodule) via pure pytree rewrites into lean,
fused replacement modules with zero duplicate weights:
- Fused parallel projections (`FusedTransition`, `FusedSwiGLU`, `FusedTriangleAttention`,
  `FusedPairWeightedAveraging`, `FusedOuterProductMean`, `FusedSlidingWindowAttention`)
- Folded AdaLN modulations and unstacked diffusion layers (`OptimizedDiffusionTransformer`,
  `OptimizedSlidingWindowTransformer`)
- Optional Hopper (SM90) / Blackwell (SM100) Mosaic GPU BF16/FP8 kernels (`HopperTransition`,
  `FP8Transition`, `HopperTriangleMultiplication`, `FP8TriangleMultiplication`,
  `FP8TriangleAttention`)

`precision="fp32"` and `precision="bf16"` remain differentiable (for gradient-based design);
`precision="fp8"` is forward-only. Core model modules stay pure and checkpoint-compatible
because all transformations happen after loading.
"""

import dataclasses
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox.nn import Identity
from jaxtyping import Array, Bool, Float, Int

from jfold.blocks.diffusion import (
    ConditionedAttention,
    ConditionedTransition,
    DiffusionTransformer,
    DiffusionTransformerLayer,
    LayerModulations,
    RenormKeys,
)
from jfold.blocks.msa import (
    MSAModule,
    OuterProductMean,
    PairWeightedAveraging,
    ProjectedOuterProductMean,
)
from jfold.blocks.pairformer import (
    PairformerStack,
    SingleUpdate,
    TriangleAttention,
    TriangleMultiplication,
)
from jfold.blocks.windows import CenteredWindows, LocalAttention, Windows
from jfold.kernels import (
    LOG2E,
    can_use_gated,
    can_use_gated_fp8,
    can_use_local_window_attn,
    can_use_tri_attn_qkvg,
    fp8_matmul,
    fused_qkvg_attention,
    gated_projection,
    gated_projection_fp8,
    is_hopper,
    is_mosaic_gpu,
    layer_norm_fp8,
    local_window_attention,
    qkvg_seq_align,
    quantize_fp8_channel,
    triangle_attention_qkvg,
)
from jfold.model import StructureModel, autocast
from jfold.nn import (
    Attention,
    LayerNorm,
    Linear,
    PairBias,
    SwiGLU,
    Transition,
    at_least_float32,
    fuse_linears,
    keep_dtypes,
    softmax,
    to_float32,
)

# ---------------------------------------------------------------------------
# FP8 weight container
# ---------------------------------------------------------------------------


class FP8Weight(eqx.Module):
    """Channel-wise `float8_e4m3fn`-quantized linear weight + `float32` scale."""

    weight: Array  # [..., out, in] float8_e4m3fn
    scale: Float[Array, "... out"]  # float32
    bias: Float[Array, "... out"] | None = None

    @classmethod
    def from_linear(cls, linear: Linear) -> "FP8Weight":
        wq, sc = quantize_fp8_channel(linear.weight)
        return cls(weight=wq, scale=sc, bias=linear.bias)


# ---------------------------------------------------------------------------
# Lean Transition & SwiGLU replacements (zero duplicate weights)
# ---------------------------------------------------------------------------


class FusedTransition(eqx.Module):
    """Inference `Transition` with `linear_a` and `linear_b` fused into one `linear_ab`."""

    norm: LayerNorm
    linear_ab: Linear
    linear_out: Linear
    split_a: int = eqx.field(static=True)

    @classmethod
    def from_transition(cls, t: Transition) -> "FusedTransition":
        return cls(
            norm=t.norm,
            linear_ab=fuse_linears(t.linear_a, t.linear_b),
            linear_out=t.linear_out,
            split_a=t.linear_a.weight.shape[-2],
        )

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        ab = self.linear_ab(self.norm(x))
        a, b = jnp.split(ab, [self.split_a], axis=-1)
        return self.linear_out(jax.nn.silu(a) * b)


class HopperTransition(eqx.Module):
    """Hopper BF16 `Transition` using fused TMA+WGMMA `gated_projection` on large inputs."""

    norm: LayerNorm
    linear_a: Linear
    linear_b: Linear
    linear_out: Linear

    @classmethod
    def from_transition(cls, t: Transition) -> "HopperTransition":
        return cls(norm=t.norm, linear_a=t.linear_a, linear_b=t.linear_b, linear_out=t.linear_out)

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        x = self.norm(x)
        if self.linear_a.compute_dtype == "bfloat16":
            x_bf16 = x.astype(jnp.bfloat16)
            if can_use_gated(x_bf16, self.linear_a.weight, self.linear_b.weight):
                h = gated_projection(
                    x_bf16,
                    self.linear_a.weight,
                    self.linear_b.weight,
                    ba=self.linear_a.bias,
                    bb=self.linear_b.bias,
                    mode="silu",
                )
                return self.linear_out(h)
        return self.linear_out(jax.nn.silu(self.linear_a(x)) * self.linear_b(x))


class FP8Transition(eqx.Module):
    """Hopper FP8 `Transition` storing only `float8_e4m3fn` up-projection weights."""

    norm: LayerNorm
    fp8_a: FP8Weight
    fp8_b: FP8Weight
    linear_out: Linear

    @classmethod
    def from_transition(cls, t: Transition) -> "FP8Transition":
        return cls(
            norm=t.norm,
            fp8_a=FP8Weight.from_linear(t.linear_a),
            fp8_b=FP8Weight.from_linear(t.linear_b),
            linear_out=t.linear_out,
        )

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        xq, xsc = layer_norm_fp8(
            x.astype(jnp.bfloat16), self.norm.weight, self.norm.bias, eps=self.norm.eps
        )
        h = gated_projection_fp8(
            xq,
            xsc,
            self.fp8_a.weight,
            self.fp8_a.scale,
            self.fp8_b.weight,
            self.fp8_b.scale,
            ba=self.fp8_a.bias,
            bb=self.fp8_b.bias,
            mode="silu",
        )
        return self.linear_out(h)


class FusedSwiGLU(eqx.Module):
    """Inference `SwiGLU` with `linear_a` and `linear_b` fused into one `linear_ab`."""

    linear_ab: Linear
    linear_out: Linear
    split_a: int = eqx.field(static=True)

    @classmethod
    def from_swiglu(cls, s: SwiGLU) -> "FusedSwiGLU":
        return cls(
            linear_ab=fuse_linears(s.linear_a, s.linear_b),
            linear_out=s.linear_out,
            split_a=s.linear_a.weight.shape[-2],
        )

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... o"]:
        a, b = jnp.split(self.linear_ab(x), [self.split_a], axis=-1)
        return self.linear_out(jax.nn.silu(a) * b)


# ---------------------------------------------------------------------------
# Lean TriangleMultiplication & TriangleAttention replacements
# ---------------------------------------------------------------------------


class HopperTriangleMultiplication(eqx.Module):
    """Hopper BF16 `TriangleMultiplication` using fused channel-major & residual `gated_projection`."""

    norm_in: LayerNorm
    linear_p: Linear
    linear_g: Linear
    norm_out: LayerNorm
    linear_out: Linear
    linear_out_g: Linear
    outgoing: bool = eqx.field(static=True)

    @classmethod
    def from_module(cls, tm: TriangleMultiplication) -> "HopperTriangleMultiplication":
        return cls(
            norm_in=tm.norm_in,
            linear_p=tm.linear_p,
            linear_g=tm.linear_g,
            norm_out=tm.norm_out,
            linear_out=tm.linear_out,
            linear_out_g=tm.linear_out_g,
            outgoing=tm.outgoing,
        )

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        pair_mask: Bool[Array, "T T"],
        *,
        residual: Float[Array, "T T Cz"] | None = None,
    ) -> Float[Array, "T T Cz"]:
        z_bf16 = self.norm_in(z).astype(jnp.bfloat16)
        if can_use_gated(z_bf16, self.linear_p.weight, self.linear_g.weight):
            ab_cm = gated_projection(
                z_bf16,
                self.linear_p.weight,
                self.linear_g.weight,
                ba=self.linear_p.bias,
                bb=self.linear_g.bias,
                mask=pair_mask,
                mode="sigmoid",
                channel_major=True,
            )
            a_cm, b_cm = ab_cm.reshape(2, -1, *z.shape[:2])
            x = jnp.moveaxis(
                jnp.einsum("cik,cjk->cij" if self.outgoing else "cki,ckj->cij", a_cm, b_cm),
                0,
                -1,
            )
        else:
            ab = gated_projection(
                z_bf16,
                self.linear_p.weight,
                self.linear_g.weight,
                ba=self.linear_p.bias,
                bb=self.linear_g.bias,
                mask=pair_mask,
                mode="sigmoid",
            )
            a, b = jnp.split(ab, 2, axis=-1)
            x = jnp.einsum("ikc,jkc->ijc" if self.outgoing else "kic,kjc->ijc", a, b)
        x_norm = self.norm_out(x).astype(jnp.bfloat16)
        fused_res = residual if (residual is not None and residual.dtype == jnp.bfloat16) else None
        out = gated_projection(
            x_norm,
            self.linear_out.weight,
            self.linear_out_g.weight,
            xb=z_bf16,
            ba=self.linear_out.bias,
            bb=self.linear_out_g.bias,
            residual=fused_res,
            mode="sigmoid",
        )
        return out if (residual is None or fused_res is not None) else residual + out


class FP8TriangleMultiplication(eqx.Module):
    """Hopper FP8 `TriangleMultiplication` storing only `float8_e4m3fn` weights (2x less VRAM)."""

    norm_in: LayerNorm
    fp8_p: FP8Weight
    fp8_g: FP8Weight
    norm_out: LayerNorm
    fp8_out: FP8Weight
    fp8_out_g: FP8Weight
    outgoing: bool = eqx.field(static=True)

    @classmethod
    def from_module(cls, tm: TriangleMultiplication) -> "FP8TriangleMultiplication":
        return cls(
            norm_in=tm.norm_in,
            fp8_p=FP8Weight.from_linear(tm.linear_p),
            fp8_g=FP8Weight.from_linear(tm.linear_g),
            norm_out=tm.norm_out,
            fp8_out=FP8Weight.from_linear(tm.linear_out),
            fp8_out_g=FP8Weight.from_linear(tm.linear_out_g),
            outgoing=tm.outgoing,
        )

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        pair_mask: Bool[Array, "T T"],
        *,
        residual: Float[Array, "T T Cz"] | None = None,
    ) -> Float[Array, "T T Cz"]:
        zq, zsc = layer_norm_fp8(
            z.astype(jnp.bfloat16),
            self.norm_in.weight,
            self.norm_in.bias,
            eps=self.norm_in.eps,
        )
        if can_use_gated_fp8(zq, self.fp8_p.weight, self.fp8_g.weight, channel_major=True):
            ab_cm = gated_projection_fp8(
                zq,
                zsc,
                self.fp8_p.weight,
                self.fp8_p.scale,
                self.fp8_g.weight,
                self.fp8_g.scale,
                ba=self.fp8_p.bias,
                bb=self.fp8_g.bias,
                mask=pair_mask,
                mode="sigmoid",
                channel_major=True,
            )
            a_cm, b_cm = ab_cm.reshape(2, -1, *z.shape[:2])
            x = jnp.moveaxis(
                jnp.einsum("cik,cjk->cij" if self.outgoing else "cki,ckj->cij", a_cm, b_cm),
                0,
                -1,
            )
        else:
            ab = gated_projection_fp8(
                zq,
                zsc,
                self.fp8_p.weight,
                self.fp8_p.scale,
                self.fp8_g.weight,
                self.fp8_g.scale,
                ba=self.fp8_p.bias,
                bb=self.fp8_g.bias,
                mask=pair_mask,
                mode="sigmoid",
            )
            a, b = jnp.split(ab, 2, axis=-1)
            x = jnp.einsum("ikc,jkc->ijc" if self.outgoing else "kic,kjc->ijc", a, b)
        xq, xsc = layer_norm_fp8(
            x.astype(jnp.bfloat16),
            self.norm_out.weight,
            self.norm_out.bias,
            eps=self.norm_out.eps,
        )
        fused_res = residual if (residual is not None and residual.dtype == jnp.bfloat16) else None
        out = gated_projection_fp8(
            xq,
            xsc,
            self.fp8_out.weight,
            self.fp8_out.scale,
            self.fp8_out_g.weight,
            self.fp8_out_g.scale,
            xb_q=zq,
            xsb=zsc,
            ba=self.fp8_out.bias,
            bb=self.fp8_out_g.bias,
            residual=fused_res,
            mode="sigmoid",
        )
        return out if (residual is None or fused_res is not None) else residual + out


def _scale_linear(linear: Linear, factor: float) -> Linear:
    return dataclasses.replace(
        linear,
        weight=(linear.weight.astype(jnp.float32) * factor).astype(linear.weight.dtype),
        bias=None
        if linear.bias is None
        else (linear.bias.astype(jnp.float32) * factor).astype(linear.bias.dtype),
    )


class FusedTriangleAttention(eqx.Module):
    """Inference `TriangleAttention` with fused QKVG projection and optional Hopper kernel."""

    norm: LayerNorm
    linear_bias: Linear  # pre-scaled by LOG2E when `bias_is_log2e=True`
    linear_qkvg: Linear
    linear_o: Linear
    num_heads: int = eqx.field(static=True)
    use_hopper: bool = eqx.field(static=True, default=True)
    bias_is_log2e: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_module(
        cls, ta: TriangleAttention, *, use_hopper: bool = True
    ) -> "FusedTriangleAttention":
        att = ta.attention
        qkvg = fuse_linears(att.linear_q, att.linear_k, att.linear_v, att.linear_g)
        use_l2 = use_hopper and is_hopper()
        bias_lin = _scale_linear(ta.linear_bias, LOG2E) if use_l2 else ta.linear_bias
        return cls(
            norm=ta.norm,
            linear_bias=bias_lin,
            linear_qkvg=qkvg,
            linear_o=att.linear_o,
            num_heads=att.num_heads,
            use_hopper=use_hopper,
            bias_is_log2e=use_l2,
        )

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        pair_mask: Bool[Array, "T T"],
        *,
        transpose: bool = False,
    ) -> Float[Array, "T T Cz"]:
        zn = self.norm(z)
        qkvg_h = (
            self.linear_qkvg(zn)
            .astype(jnp.bfloat16)
            .reshape(*zn.shape[:2], 4, self.num_heads, -1)
        )
        bias_raw = self.linear_bias(zn)
        bias = (
            jnp.transpose(bias_raw, (2, 1, 0)) if transpose else jnp.moveaxis(bias_raw, -1, 0)
        ).astype(jnp.bfloat16)
        min_bias = (
            jnp.bfloat16(-1e9 * LOG2E) if self.bias_is_log2e else jnp.finfo(jnp.bfloat16).min / 2
        )
        bias = jnp.where(pair_mask.any(1 if transpose else 0), bias, min_bias)
        o = triangle_attention_qkvg(
            qkvg_h,
            bias,
            col_mode=transpose,
            bias_is_log2e=self.bias_is_log2e,
            use_mosaic_gpu=self.use_hopper,
        )
        return self.linear_o(o.reshape(*o.shape[:-2], -1))


class FP8TriangleAttention(eqx.Module):
    """Hopper/Blackwell FP8 `TriangleAttention` storing only `float8_e4m3fn` QKVG weights."""

    norm: LayerNorm
    linear_bias: Linear  # pre-scaled by LOG2E when `bias_is_log2e=True` (Hopper SM90 kernel)
    fp8_qkvg: FP8Weight
    linear_o: Linear
    num_heads: int = eqx.field(static=True)
    bias_is_log2e: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_module(cls, ta: TriangleAttention | FusedTriangleAttention) -> "FP8TriangleAttention":
        use_l2 = is_hopper()
        if isinstance(ta, FusedTriangleAttention):
            if use_l2 and not ta.bias_is_log2e:
                bias_lin = _scale_linear(ta.linear_bias, LOG2E)
            elif not use_l2 and ta.bias_is_log2e:
                bias_lin = _scale_linear(ta.linear_bias, 1.0 / LOG2E)
            else:
                bias_lin = ta.linear_bias
            return cls(
                norm=ta.norm,
                linear_bias=bias_lin,
                fp8_qkvg=FP8Weight.from_linear(ta.linear_qkvg),
                linear_o=ta.linear_o,
                num_heads=ta.num_heads,
                bias_is_log2e=use_l2,
            )
        att = ta.attention
        qkvg = fuse_linears(att.linear_q, att.linear_k, att.linear_v, att.linear_g)
        return cls(
            norm=ta.norm,
            linear_bias=_scale_linear(ta.linear_bias, LOG2E) if use_l2 else ta.linear_bias,
            fp8_qkvg=FP8Weight.from_linear(qkvg),
            linear_o=att.linear_o,
            num_heads=att.num_heads,
            bias_is_log2e=use_l2,
        )

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        pair_mask: Bool[Array, "T T"],
        *,
        transpose: bool = False,
    ) -> Float[Array, "T T Cz"]:
        zq, zsc = layer_norm_fp8(
            z.astype(jnp.bfloat16), self.norm.weight, self.norm.bias, eps=self.norm.eps
        )
        qkvg_h = fp8_matmul(
            zq, zsc, self.fp8_qkvg.weight, self.fp8_qkvg.scale, self.fp8_qkvg.bias
        ).reshape(*z.shape[:2], 4, self.num_heads, -1)
        bias_raw = self.linear_bias(
            zq.astype(jnp.bfloat16) * zsc[..., None].astype(jnp.bfloat16)
        )
        bias = (
            jnp.transpose(bias_raw, (2, 1, 0)) if transpose else jnp.moveaxis(bias_raw, -1, 0)
        ).astype(jnp.bfloat16)
        min_bias = (
            jnp.bfloat16(-1e9 * LOG2E) if self.bias_is_log2e else jnp.finfo(jnp.bfloat16).min / 2
        )
        bias = jnp.where(pair_mask.any(1 if transpose else 0), bias, min_bias)
        use_mgpu = can_use_tri_attn_qkvg(qkvg_h, bias, col_mode=transpose)
        o = triangle_attention_qkvg(
            qkvg_h,
            bias,
            col_mode=transpose,
            bias_is_log2e=self.bias_is_log2e,
            use_mosaic_gpu=use_mgpu,
        )
        return self.linear_o(o.reshape(*o.shape[:-2], -1))


# ---------------------------------------------------------------------------
# Lean MSA replacements (zero duplicate weights)
# ---------------------------------------------------------------------------


class FusedPairWeightedAveraging(eqx.Module):
    """Inference `PairWeightedAveraging` with fused V+G projection."""

    norm_m: LayerNorm
    linear_vg: Linear
    norm_z: LayerNorm
    linear_b: Linear
    linear_o: Linear
    num_heads: int = eqx.field(static=True)
    split_v: int = eqx.field(static=True)

    @classmethod
    def from_module(cls, pwa: PairWeightedAveraging) -> "FusedPairWeightedAveraging":
        return cls(
            norm_m=pwa.norm_m,
            linear_vg=fuse_linears(pwa.linear_v, pwa.linear_g),
            norm_z=pwa.norm_z,
            linear_b=pwa.linear_b,
            linear_o=pwa.linear_o,
            num_heads=pwa.num_heads,
            split_v=pwa.linear_v.weight.shape[-2],
        )

    def __call__(
        self, m: Float[Array, "S T Cm"], z: Float[Array, "T T Cz"], mask: Bool[Array, " T"]
    ) -> Float[Array, "S T Cm"]:
        m = self.norm_m(m)
        heads = lambda x: x.reshape(*x.shape[:-1], self.num_heads, -1)
        v_raw, g_raw = jnp.split(self.linear_vg(m), [self.split_v], axis=-1)
        v = heads(v_raw)
        b = jnp.moveaxis(self.linear_b(self.norm_z(z)), -1, 0)
        w = softmax(jnp.where(mask[None, None, :], b, -1e9), axis=-1).astype(v.dtype)
        o = jnp.einsum("hij,sjhc->sihc", w, v, preferred_element_type=jnp.float32).astype(v.dtype)
        o = o * heads(jax.nn.sigmoid(g_raw))
        return self.linear_o(o.reshape(*o.shape[:-2], -1))


def _fused_outer_product_sum(
    norm: LayerNorm,
    linear_ab: Linear,
    split_a: int,
    m: Float[Array, "S T Cm"],
    msa_mask: Bool[Array, "S T"],
):
    m = norm(m)
    mask = msa_mask[..., None].astype(m.dtype)
    a_raw, b_raw = jnp.split(linear_ab(m), [split_a], axis=-1)
    a, b = a_raw * mask, b_raw * mask
    outer = jnp.einsum("sic,sjd->ijcd", a, b, preferred_element_type=jnp.float32)
    mask_f32 = msa_mask.astype(jnp.float32)
    count = jnp.einsum("si,sj->ij", mask_f32, mask_f32)
    return outer.reshape(*outer.shape[:2], -1).astype(m.dtype), count


class FusedOuterProductMean(eqx.Module):
    """Inference `OuterProductMean` / `ProjectedOuterProductMean` / `ClampedOuterProductMean`."""

    norm: LayerNorm
    linear_ab: Linear
    linear_out: Linear
    split_a: int = eqx.field(static=True)
    variant: Literal["boltz", "projected", "clamped"] = eqx.field(static=True)
    eps: float = eqx.field(static=True, default=1e-3)

    @classmethod
    def from_module(
        cls,
        opm: OuterProductMean | ProjectedOuterProductMean,
        variant: Literal["boltz", "projected", "clamped"],
    ) -> "FusedOuterProductMean":
        return cls(
            norm=opm.norm,
            linear_ab=fuse_linears(opm.linear_a, opm.linear_b),
            linear_out=opm.linear_out,
            split_a=opm.linear_a.weight.shape[-2],
            variant=variant,
            eps=getattr(opm, "eps", 1e-3),
        )

    def __call__(
        self, m: Float[Array, "S T Cm"], msa_mask: Bool[Array, "S T"]
    ) -> Float[Array, "T T Cz"]:
        outer, count = _fused_outer_product_sum(
            self.norm, self.linear_ab, self.split_a, m, msa_mask
        )
        if self.variant == "boltz":
            return self.linear_out(outer / jnp.maximum(count, 1)[..., None])
        if self.variant == "projected":
            return self.linear_out(outer) / (count + self.eps)[..., None]
        return self.linear_out(outer) / jnp.maximum(count, 1)[..., None]


# ---------------------------------------------------------------------------
# Lean DiffusionTransformer & SlidingWindowTransformer replacements
# ---------------------------------------------------------------------------


def _fold_adaln_pair(norm_s: LayerNorm, l_scale: Linear, l_shift: Linear, dtype: jnp.dtype):
    """Fold `norm_s`'s affine scale/offset into `[l_scale; l_shift]`."""
    w = jnp.concatenate([l_scale.weight, l_shift.weight], axis=-2).astype(jnp.float32)
    b = jnp.zeros(w.shape[:2], jnp.float32)
    if norm_s.bias is not None:
        b = b + jnp.einsum("loc,lc->lo", w, norm_s.bias.astype(jnp.float32))
    if norm_s.weight is not None:
        w = w * norm_s.weight[:, None, :].astype(jnp.float32)
    if l_scale.bias is not None or l_shift.bias is not None:
        bs = (
            jnp.zeros(l_scale.weight.shape[:2], jnp.float32)
            if l_scale.bias is None
            else l_scale.bias.astype(jnp.float32)
        )
        bf = (
            jnp.zeros(l_shift.weight.shape[:2], jnp.float32)
            if l_shift.bias is None
            else l_shift.bias.astype(jnp.float32)
        )
        b = b + jnp.concatenate([bs, bf], axis=-1)
    return w.astype(dtype), b.astype(dtype)


class FoldedModulations(eqx.Module):
    """Pre-folded `AdaLN.norm_s` + stacked modulation/gate projections across all layers."""

    w_ss: Float[Array, "Oss Cs"]
    b_ss: Float[Array, " Oss"]
    w_g: Float[Array, "Og Cs"]
    b_g: Float[Array, " Og"]
    eps: float = eqx.field(static=True)
    num_layers: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    compute_dtype: str = eqx.field(static=True, default="bfloat16")

    def __call__(self, s: Float[Array, "N Cs"]) -> tuple[LayerModulations, ...]:
        dtype = jnp.dtype(self.compute_dtype)
        n = s.shape[0]
        sn = jax.nn.standardize(at_least_float32(s), epsilon=self.eps, algorithm="stable").astype(
            dtype
        )
        o_ss = (
            jnp.einsum("nc,oc->no", sn, self.w_ss, preferred_element_type=jnp.float32)
            + self.b_ss.astype(jnp.float32)
        ).astype(dtype)
        o_g = jax.nn.sigmoid(
            jnp.einsum("nc,oc->no", s.astype(dtype), self.w_g, preferred_element_type=jnp.float32)
            + self.b_g.astype(jnp.float32)
        ).astype(dtype)
        o_ss = o_ss.reshape(n, 4, self.num_layers, self.out_dim).transpose(1, 2, 0, 3)
        o_g = o_g.reshape(n, 2, self.num_layers, self.out_dim).transpose(1, 2, 0, 3)
        a_sc = jax.nn.sigmoid(o_ss[0]).astype(dtype)
        t_sc = jax.nn.sigmoid(o_ss[2]).astype(dtype)
        return tuple(
            LayerModulations(
                attn_scale=a_sc[i],
                attn_shift=o_ss[1, i],
                keys_scale=None,
                keys_shift=None,
                trans_scale=t_sc[i],
                trans_shift=o_ss[3, i],
                attn_gate=o_g[0, i],
                trans_gate=o_g[1, i],
            )
            for i in range(self.num_layers)
        )


class UnfoldedModulations(eqx.Module):
    """Fallback per-layer fused AdaLN modulation projections (used for fp32 or SeparateKeys)."""

    attn_norm_s: LayerNorm
    attn_ss: Linear
    keys_norm_s: LayerNorm | None
    keys_ss: Linear | None
    trans_norm_s: LayerNorm
    trans_ss: Linear
    gates: Linear

    def __call__(self, s: Float[Array, "N Cs"]) -> tuple[LayerModulations, ...]:
        packed = (
            self.attn_norm_s,
            self.attn_ss,
            self.keys_norm_s,
            self.keys_ss,
            self.trans_norm_s,
            self.trans_ss,
            self.gates,
        )
        arrays, static = eqx.partition(packed, eqx.is_array)

        def one_layer(arr):
            a_ns, a_l, k_ns, k_l, t_ns, t_l, g_l = eqx.combine(arr, static)
            a_sc, a_sh = jnp.split(a_l(a_ns(s)), 2, axis=-1)
            if k_l is None:
                k_sc, k_sh = None, None
            else:
                k_sc, k_sh = jnp.split(k_l(k_ns(s)), 2, axis=-1)
                k_sc = jax.nn.sigmoid(k_sc)
            t_sc, t_sh = jnp.split(t_l(t_ns(s)), 2, axis=-1)
            g_at, g_tr = jnp.split(jax.nn.sigmoid(g_l(s)), 2, axis=-1)
            return LayerModulations(
                attn_scale=jax.nn.sigmoid(a_sc),
                attn_shift=a_sh,
                keys_scale=k_sc,
                keys_shift=k_sh,
                trans_scale=jax.nn.sigmoid(t_sc),
                trans_shift=t_sh,
                attn_gate=g_at,
                trans_gate=g_tr,
            )

        stacked = jax.vmap(one_layer)(arrays)
        num_layers = stacked.attn_scale.shape[0]
        at_i = lambda tree, i: jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)
        return tuple(at_i(stacked, i) for i in range(num_layers))


class OptimizedDiffusionLayer(eqx.Module):
    """One unstacked, weight-fused diffusion layer with zero duplicate weights."""

    attn_norm_a: LayerNorm
    linear_qkvg: Linear | None
    linear_qg: Linear | None
    linear_kv: Linear | None
    keys_norm_a: LayerNorm | None
    linear_o: Linear
    trans_norm_a: LayerNorm
    linear_ab: Linear
    linear_out: Linear
    post_norm: LayerNorm | Identity
    qkv_splits: tuple[int, ...] = eqx.field(static=True)
    qg_splits: tuple[int, ...] = eqx.field(static=True)
    kv_splits: tuple[int, ...] = eqx.field(static=True)
    ab_splits: tuple[int, ...] = eqx.field(static=True)
    keys_kind: Literal["none", "renorm", "separate"] = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    flash: bool = eqx.field(static=True)


class OptimizedDiffusionTransformer(eqx.Module):
    """Inference `DiffusionTransformer` with unstacked fused layers, folded AdaLN modulations,
    and optional Hopper Mosaic GPU attention (single CUDA Graph per denoising step)."""

    pair_bias: PairBias
    mod_proj: FoldedModulations | UnfoldedModulations
    layers: tuple[OptimizedDiffusionLayer, ...]
    windows: Windows | None = eqx.field(static=True, default=None)
    use_hopper: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_transformer(
        cls, t: DiffusionTransformer, *, use_hopper: bool = True
    ) -> "OptimizedDiffusionTransformer":
        att_m, trans_m = t.layers.attention, t.layers.transition
        is_local = isinstance(att_m.attention, LocalAttention)
        windows = att_m.attention.windows if is_local else None
        attn = att_m.attention.attention if is_local else att_m.attention
        num_layers = t.pair_bias.linear.weight.shape[0]
        num_heads = attn.num_heads
        head_dim = attn.linear_q.weight.shape[-2] // num_heads

        if att_m.keys is None:
            keys_kind: Literal["none", "renorm", "separate"] = "none"
            qkvg = fuse_linears(attn.linear_q, attn.linear_k, attn.linear_v, attn.linear_g)
            qkv_splits = tuple(
                np.cumsum(
                    [l.weight.shape[-2] for l in (attn.linear_q, attn.linear_k, attn.linear_v)]
                ).tolist()
            )
            qg = kv = None
            qg_splits = kv_splits = ()
            keys_norm_a = None
        else:
            keys_kind = "renorm" if isinstance(att_m.keys, RenormKeys) else "separate"
            qkvg = None
            qkv_splits = ()
            qg = fuse_linears(attn.linear_q, attn.linear_g)
            qg_splits = (attn.linear_q.weight.shape[-2],)
            kv = fuse_linears(attn.linear_k, attn.linear_v)
            kv_splits = (attn.linear_k.weight.shape[-2],)
            keys_norm_a = att_m.keys.adaln.norm_a

        trans_linears = (
            (trans_m.linear_a, trans_m.linear_b, trans_m.linear_c)
            if trans_m.linear_c is not None
            else (trans_m.linear_a, trans_m.linear_b)
        )
        ab = fuse_linears(*trans_linears)
        ab_splits = tuple(np.cumsum([l.weight.shape[-2] for l in trans_linears[:-1]]).tolist())

        # Fold AdaLN norm_s + scale/shift + gate projections into two flat GEMMs when eligible.
        if (
            att_m.keys is None
            and att_m.adaln.linear_scale.compute_dtype == "bfloat16"
            and trans_m.adaln.linear_scale.compute_dtype == "bfloat16"
            and att_m.linear_gate.compute_dtype == "bfloat16"
            and trans_m.linear_gate.compute_dtype == "bfloat16"
            and att_m.adaln.norm_s.eps == trans_m.adaln.norm_s.eps
        ):
            dtype = jnp.bfloat16
            w_att, b_att = _fold_adaln_pair(
                att_m.adaln.norm_s, att_m.adaln.linear_scale, att_m.adaln.linear_shift, dtype
            )
            w_tr, b_tr = _fold_adaln_pair(
                trans_m.adaln.norm_s, trans_m.adaln.linear_scale, trans_m.adaln.linear_shift, dtype
            )
            _, _, cs = w_att.shape
            out_dim = att_m.adaln.linear_scale.weight.shape[-2]
            w_ss = jnp.stack(
                [w_att[:, :out_dim], w_att[:, out_dim:], w_tr[:, :out_dim], w_tr[:, out_dim:]],
                axis=0,
            )
            b_ss = jnp.stack(
                [b_att[:, :out_dim], b_att[:, out_dim:], b_tr[:, :out_dim], b_tr[:, out_dim:]],
                axis=0,
            )
            w_g = jnp.stack(
                [
                    att_m.linear_gate.weight.astype(dtype),
                    trans_m.linear_gate.weight.astype(dtype),
                ],
                axis=0,
            )
            b_ag = (
                jnp.zeros((num_layers, out_dim), dtype)
                if att_m.linear_gate.bias is None
                else att_m.linear_gate.bias.astype(dtype)
            )
            b_tg = (
                jnp.zeros((num_layers, out_dim), dtype)
                if trans_m.linear_gate.bias is None
                else trans_m.linear_gate.bias.astype(dtype)
            )
            b_g = jnp.stack([b_ag, b_tg], axis=0)
            mod_proj: FoldedModulations | UnfoldedModulations = FoldedModulations(
                w_ss=w_ss.reshape(-1, cs),
                b_ss=b_ss.reshape(-1),
                w_g=w_g.reshape(-1, cs),
                b_g=b_g.reshape(-1),
                eps=att_m.adaln.norm_s.eps,
                num_layers=num_layers,
                out_dim=out_dim,
                compute_dtype="bfloat16",
            )
        else:
            mod_proj = UnfoldedModulations(
                attn_norm_s=att_m.adaln.norm_s,
                attn_ss=fuse_linears(att_m.adaln.linear_scale, att_m.adaln.linear_shift),
                keys_norm_s=None if att_m.keys is None else att_m.keys.adaln.norm_s,
                keys_ss=None
                if att_m.keys is None
                else fuse_linears(
                    att_m.keys.adaln.linear_scale, att_m.keys.adaln.linear_shift
                ),
                trans_norm_s=trans_m.adaln.norm_s,
                trans_ss=fuse_linears(trans_m.adaln.linear_scale, trans_m.adaln.linear_shift),
                gates=fuse_linears(att_m.linear_gate, trans_m.linear_gate),
            )

        at_i = lambda tree, i: jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)
        layers = tuple(
            OptimizedDiffusionLayer(
                attn_norm_a=at_i(att_m.adaln.norm_a, i),
                linear_qkvg=None if qkvg is None else at_i(qkvg, i),
                linear_qg=None if qg is None else at_i(qg, i),
                linear_kv=None if kv is None else at_i(kv, i),
                keys_norm_a=None if keys_norm_a is None else at_i(keys_norm_a, i),
                linear_o=at_i(attn.linear_o, i),
                trans_norm_a=at_i(trans_m.adaln.norm_a, i),
                linear_ab=at_i(ab, i),
                linear_out=at_i(trans_m.linear_out, i),
                post_norm=at_i(t.layers.post_norm, i),
                qkv_splits=qkv_splits,
                qg_splits=qg_splits,
                kv_splits=kv_splits,
                ab_splits=ab_splits,
                keys_kind=keys_kind,
                num_heads=num_heads,
                head_dim=head_dim,
                flash=bool(attn.flash),
            )
            for i in range(num_layers)
        )
        return cls(
            pair_bias=t.pair_bias,
            mod_proj=mod_proj,
            layers=layers,
            windows=windows,
            use_hopper=use_hopper,
        )

    def _can_hopper_token(self, seq_len: int) -> bool:
        l0 = self.layers[0]
        return (
            self.use_hopper
            and self.windows is None
            and l0.flash
            and l0.keys_kind == "none"
            and l0.linear_qkvg is not None
            and l0.linear_qkvg.compute_dtype == "bfloat16"
            and is_mosaic_gpu()
            and seq_len >= 64
            and l0.head_dim in (32, 48, 64, 128)
        )

    def _can_hopper_local(self, num_atoms: int) -> bool:
        l0 = self.layers[0]
        q_lin = l0.linear_qkvg if l0.linear_qkvg is not None else l0.linear_qg
        return (
            self.use_hopper
            and isinstance(self.windows, CenteredWindows)
            and self.windows.queries == 32
            and self.windows.keys == 128
            and l0.flash
            and q_lin is not None
            and q_lin.compute_dtype == "bfloat16"
            and is_hopper()
            and num_atoms >= 64
            and l0.head_dim in (32, 64)
        )

    def window_index(
        self, mask: Bool[Array, " N"]
    ) -> tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]]:
        return self.windows.key_index(mask)

    def modulations(self, s: Float[Array, "N Cs"]) -> tuple[LayerModulations, ...]:
        return self.mod_proj(s)

    def pair_biases(self, z: Float[Array, "... Cz"]) -> Float[Array, "layers heads ..."]:
        p = self.pair_bias
        x = jax.nn.standardize(at_least_float32(z), epsilon=p.norm.eps, algorithm="stable")
        weight = p.linear.weight
        bias = jnp.zeros(weight.shape[:2], x.dtype)
        if p.norm.bias is not None:
            bias = bias + jnp.einsum("lhc,lc->lh", weight, p.norm.bias)
        if p.norm.weight is not None:
            weight = weight * p.norm.weight[:, None, :]
        if p.linear.bias is not None:
            bias = bias + p.linear.bias
        bias_broadcast = bias.reshape(*bias.shape, *[1] * (z.ndim - 1))
        if p.linear.compute_dtype is not None:
            dtype = jnp.dtype(p.linear.compute_dtype)
            out = jnp.einsum(
                "...c,lhc->lh...",
                x.astype(dtype),
                weight.astype(dtype),
                preferred_element_type=jnp.float32,
            )
            return (out + bias_broadcast).astype(dtype)
        out = jnp.einsum("...c,lhc->lh...", x, weight)
        return (out + bias_broadcast).astype(z.dtype)

    def prepare_token_biases(
        self,
        z: Float[Array, "T T Cz"],
        token_mask: Bool[Array, " T"],
        *,
        extra_bias: Float[Array, "... T T"] | None = None,
    ) -> tuple[tuple[Array, ...], bool, bool]:
        biases = self.pair_biases(z)
        if extra_bias is not None:
            biases = (biases + extra_bias).astype(biases.dtype)
        l0 = self.layers[0]
        pre_masked = l0.flash
        bias_is_log2e = False
        if pre_masked:
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            biases = jnp.where(
                token_mask[None, None, None, :], biases.astype(jnp.bfloat16), min_bias
            )
            tok_len = token_mask.shape[0]
            if self._can_hopper_token(tok_len):
                biases = (jnp.maximum(biases.astype(jnp.float32), -1e9) * LOG2E).astype(
                    jnp.bfloat16
                )
                pad_m = qkvg_seq_align(tok_len, l0.head_dim) - tok_len
                if pad_m:
                    biases = jnp.pad(biases, [(0, 0), (0, 0), (0, pad_m), (0, 0)])
                    biases = jnp.pad(
                        biases,
                        [(0, 0), (0, 0), (0, 0), (0, pad_m)],
                        constant_values=jnp.bfloat16(-1e9),
                    )
                bias_is_log2e = True
        return tuple(biases[i] for i in range(len(self.layers))), pre_masked, bias_is_log2e

    def prepare_atom_biases(
        self,
        p: Float[Array, "NW queries keys Cp"],
        atom_mask: Bool[Array, " N"],
        window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]] | None = None,
    ) -> tuple[tuple[Array, ...], bool, bool]:
        biases = self.pair_biases(p)
        num_atoms = atom_mask.shape[0]
        if window_index is not None and self._can_hopper_local(num_atoms):
            _, valid = window_index
            biases = (
                jnp.maximum(
                    jnp.where(valid[None, None, :, None, :], biases.astype(jnp.float32), -1e9),
                    -1e9,
                )
                * LOG2E
            ).astype(jnp.bfloat16)
            return tuple(biases[i] for i in range(len(self.layers))), True, True
        return tuple(biases[i] for i in range(len(self.layers))), False, False

    def __call__(
        self,
        a: Float[Array, "N Ca"],
        s: Float[Array, "N Cs"],
        biases: Float[Array, "layers heads ..."] | tuple[Array, ...],
        mask: Bool[Array, " N"],
        *,
        modulations: LayerModulations | tuple[LayerModulations, ...] | None = None,
        window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]] | None = None,
        pre_masked: bool = False,
        bias_is_log2e: bool = False,
    ) -> Float[Array, "N Ca"]:
        num_layers = len(self.layers)
        is_local = self.windows is not None
        if is_local and window_index is None:
            window_index = self.windows.key_index(mask)

        orig_len = a.shape[0]
        use_hopper_qkvg = self._can_hopper_token(orig_len)
        use_hopper_local = is_local and self._can_hopper_local(orig_len)

        bias_tuple: tuple[Array, ...] = (
            biases if isinstance(biases, tuple) else tuple(biases[i] for i in range(num_layers))
        )

        pad_len = 0
        if use_hopper_qkvg:
            if not pre_masked:
                bias_tuple = tuple(
                    jnp.where(mask[None, None, :], b.astype(jnp.bfloat16), jnp.bfloat16(-1e9))
                    for b in bias_tuple
                )
            else:
                bias_tuple = tuple(b.astype(jnp.bfloat16) for b in bias_tuple)
            bias_len = bias_tuple[0].shape[-1]
            if bias_len > orig_len:
                pad_len = bias_len - orig_len
                a = jnp.pad(a, [(0, pad_len), (0, 0)])
                if modulations is None:
                    modulations = self.modulations(jnp.pad(s, [(0, pad_len), (0, 0)]))
                elif isinstance(modulations, tuple):
                    modulations = tuple(
                        jax.tree.map(
                            lambda x: None if x is None else jnp.pad(x, [(0, pad_len), (0, 0)]), m
                        )
                        for m in modulations
                    )
                else:
                    modulations = jax.tree.map(
                        lambda x: None if x is None else jnp.pad(x, [(0, 0), (0, pad_len), (0, 0)]),
                        modulations,
                    )
        elif use_hopper_local and not pre_masked:
            _, valid = window_index
            bias_tuple = tuple(
                jnp.where(valid[None, :, None, :], b.astype(jnp.bfloat16), jnp.bfloat16(-1e9))
                for b in bias_tuple
            )
            pre_masked = True

        if modulations is None:
            mod_tuple = self.modulations(s)
        elif isinstance(modulations, tuple):
            mod_tuple = modulations
        else:
            at_i = lambda tree, i: jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)
            mod_tuple = tuple(at_i(modulations, i) for i in range(num_layers))

        def run_layer(layer: OptimizedDiffusionLayer, bias: Array, mod: LayerModulations, a: Array):
            x = mod.attn_scale * layer.attn_norm_a(a) + mod.attn_shift
            if use_hopper_qkvg:
                qkvg_h = (
                    layer.linear_qkvg(x)
                    .astype(jnp.bfloat16)
                    .reshape(x.shape[0], 4, layer.num_heads, layer.head_dim)
                )
                o = fused_qkvg_attention(qkvg_h, bias, bias_is_log2e=bias_is_log2e)
                att_out = layer.linear_o(o.reshape(x.shape[0], -1))
            else:
                if layer.linear_qkvg is not None:
                    q, k, v, g = jnp.split(layer.linear_qkvg(x), layer.qkv_splits, axis=-1)
                else:
                    kv_src = x if layer.keys_kind == "renorm" else a
                    kv_in = mod.keys_scale * layer.keys_norm_a(kv_src) + mod.keys_shift
                    q, g = jnp.split(layer.linear_qg(x), layer.qg_splits, axis=-1)
                    k, v = jnp.split(layer.linear_kv(kv_in), layer.kv_splits, axis=-1)
                heads = lambda y: y.reshape(*y.shape[:-1], layer.num_heads, layer.head_dim)
                if is_local:
                    if use_hopper_local:
                        qh, kh, vh, gh = (heads(y).astype(jnp.bfloat16) for y in (q, k, v, g))
                        if can_use_local_window_attn(
                            qh, kh, vh, gh, bias, queries=self.windows.queries, keys=self.windows.keys
                        ):
                            out = local_window_attention(
                                qh,
                                kh,
                                vh,
                                gh,
                                bias,
                                queries=self.windows.queries,
                                keys=self.windows.keys,
                                bias_is_log2e=bias_is_log2e,
                            )
                            att_out = layer.linear_o(out.reshape(*out.shape[:-2], -1))
                        else:
                            att_out = _local_attend_jax(
                                layer, q, k, v, g, bias, window_index, self.windows
                            )
                    else:
                        att_out = _local_attend_jax(
                            layer, q, k, v, g, bias, window_index, self.windows
                        )
                else:
                    att_out = _token_attend_jax(
                        layer, q, k, v, g, bias, None if pre_masked else mask
                    )
            a = a + mod.attn_gate * att_out
            xt = mod.trans_scale * layer.trans_norm_a(a) + mod.trans_shift
            parts = jnp.split(layer.linear_ab(xt), layer.ab_splits, axis=-1)
            b = jax.nn.silu(parts[0]) * parts[1]
            if len(parts) == 3:
                b = b * parts[2]
            a = a + mod.trans_gate * layer.linear_out(b)
            return layer.post_norm(a)

        @jax.checkpoint
        def step(a, layer, bias, mod):
            return keep_dtypes(run_layer(layer, bias, mod, a), a)

        for layer, bias, mod in zip(self.layers, bias_tuple, mod_tuple):
            a = step(a, layer, bias, mod)
        return a[:orig_len] if pad_len else a


def _token_attend_jax(
    layer: OptimizedDiffusionLayer,
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    bias: Array,
    key_mask: Bool[Array, " N"] | None,
) -> Array:
    from jfold.nn import FLASH_ALIGN

    heads = lambda y: y.reshape(*y.shape[:-1], layer.num_heads, layer.head_dim)
    if layer.flash:
        q_len, k_len = q.shape[0], k.shape[0]
        q_h, k_h, v_h = (heads(y).astype(jnp.bfloat16) for y in (q, k, v))
        if layer.head_dim % 8 == 0 and layer.head_dim <= 128:
            q_pad, k_pad = -q_len % FLASH_ALIGN, -k_len % FLASH_ALIGN
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            if q_pad:
                q_h = jnp.pad(q_h, [(0, q_pad), (0, 0), (0, 0)])
            if k_pad:
                k_h = jnp.pad(k_h, [(0, k_pad), (0, 0), (0, 0)])
                v_h = jnp.pad(v_h, [(0, k_pad), (0, 0), (0, 0)])
            b = bias.astype(jnp.bfloat16)
            if q_pad or k_pad:
                b = jnp.pad(b, [(0, 0), (0, q_pad), (0, k_pad)])
            if key_mask is not None:
                km = jnp.pad(key_mask, (0, k_pad)) if k_pad else key_mask
                b = jnp.where(km[None, None, :], b, min_bias)
            elif k_pad:
                b = b.at[:, :, k_len:].set(min_bias)
            o = jax.nn.dot_product_attention(q_h, k_h, v_h, bias=b, implementation="cudnn")
            if q_pad:
                o = o[:q_len]
        else:
            mask = None if key_mask is None else key_mask[None, None, :]
            o = jax.nn.dot_product_attention(q_h, k_h, v_h, bias=bias.astype(jnp.bfloat16), mask=mask)
        o = o * heads(jax.nn.sigmoid(g)).astype(o.dtype)
        return layer.linear_o(o.reshape(*o.shape[:-2], -1))
    q_h, k_h, v_h, bias_f = to_float32((heads(q), heads(k), heads(v), bias))
    mask = None if key_mask is None else key_mask[None, None, :]
    o = jax.nn.dot_product_attention(q_h, k_h, v_h, bias=bias_f, mask=mask)
    o = o * heads(jax.nn.sigmoid(g))
    return layer.linear_o(o.reshape(*o.shape[:-2], -1))


def _local_attend_jax(
    layer: OptimizedDiffusionLayer,
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    bias: Array,
    window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]],
    windows: Windows,
) -> Array:
    heads = lambda y: y.reshape(*y.shape[:-1], layer.num_heads, layer.head_dim)
    index, valid = window_index
    q_w = windows.query_blocks(heads(q))
    k_w = heads(k)[index]
    v_w = heads(v)[index]
    if layer.flash:
        q_w, k_w, v_w, bias_w = (x.astype(jnp.bfloat16) for x in (q_w, k_w, v_w, bias))
    else:
        q_w, k_w, v_w, bias_w = to_float32((q_w, k_w, v_w, bias))
    out = jax.vmap(
        lambda q0, k0, v0, b0, m0: jax.nn.dot_product_attention(
            q0, k0, v0, bias=b0, mask=m0[None, None, :]
        ),
        in_axes=(0, 0, 0, 1, 0),
    )(q_w, k_w, v_w, bias_w, valid)
    out = out.reshape(-1, *out.shape[2:])[: q.shape[0]]
    out = out * heads(jax.nn.sigmoid(g)).astype(out.dtype)
    return layer.linear_o(out.reshape(*out.shape[:-2], -1))


class FusedSlidingWindowAttention(eqx.Module):
    """Inference `esmfold2.SlidingWindowAttention` with fused QKVG projection."""

    linear_qkvg: Linear
    linear_o: Linear
    splits: tuple[int, int, int] = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    half_window: int = eqx.field(static=True)
    block: int = eqx.field(static=True, default=32)
    flash: bool = eqx.field(static=True, default=False)

    @classmethod
    def from_module(cls, swa) -> "FusedSlidingWindowAttention":
        splits = tuple(
            np.cumsum([l.weight.shape[-2] for l in (swa.linear_q, swa.linear_k, swa.linear_v)]).tolist()
        )
        return cls(
            linear_qkvg=fuse_linears(swa.linear_q, swa.linear_k, swa.linear_v, swa.linear_g),
            linear_o=swa.linear_o,
            splits=splits,
            num_heads=swa.num_heads,
            half_window=swa.half_window,
            block=swa.block,
            flash=swa.flash,
        )

    def window_index(self, mask: Bool[Array, " N"]):
        from jfold.models.esmfold2 import SlidingWindowIndex

        n = mask.shape[0]
        order = jnp.argsort(~mask, stable=True)
        inv_order = jnp.empty_like(order).at[order].set(jnp.arange(n, dtype=order.dtype))
        windows = CenteredWindows(queries=self.block, keys=self.block + 2 * self.half_window)
        index, valid = windows.key_index(mask[order])
        position = windows.query_blocks(jnp.arange(n))
        near = jnp.abs(position[:, :, None] - index[:, None, :]) <= self.half_window
        return SlidingWindowIndex(
            order=order, inv_order=inv_order, index=index, allowed=near & valid[:, None, :]
        )

    def __call__(
        self,
        x: Float[Array, "N d"],
        rope: tuple[Float[Array, "N R"], Float[Array, "N R"]],
        mask: Bool[Array, " N"],
        *,
        window_index=None,
    ) -> Float[Array, "N d"]:
        from jfold.models.esmfold2 import _rms_norm, _rotate

        heads = lambda y: y.reshape(*y.shape[:-1], self.num_heads, -1)
        cos, sin = rope
        q_raw, k_raw, v_raw, g_raw = jnp.split(self.linear_qkvg(x), self.splits, axis=-1)
        q = _rotate(_rms_norm(heads(q_raw)), cos, sin)
        k = _rotate(_rms_norm(heads(k_raw)), cos, sin)
        v = heads(v_raw)
        if self.flash and self.linear_qkvg.compute_dtype == "bfloat16":
            q, k, v = q.astype(jnp.bfloat16), k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)
        w = self.window_index(mask) if window_index is None else window_index
        q, k, v = q[w.order], k[w.order], v[w.order]
        windows = CenteredWindows(queries=self.block, keys=self.block + 2 * self.half_window)
        out = jax.vmap(lambda q0, k0, v0, a0: jax.nn.dot_product_attention(q0, k0, v0, mask=a0[None]))(
            windows.query_blocks(q), k[w.index], v[w.index], w.allowed
        )
        out = out.reshape(-1, x.shape[-1])[: x.shape[0]][w.inv_order].astype(x.dtype)
        return self.linear_o(out * jax.nn.sigmoid(g_raw))


class OptimizedSlidingWindowLayer(eqx.Module):
    """One unstacked, weight-fused `esmfold2.SlidingWindowLayer`."""

    modulation: Linear
    attention: FusedSlidingWindowAttention
    ffn: FusedSwiGLU

    def __call__(self, x, modulation, rope, mask, *, window_index=None):
        from jfold.models.esmfold2 import _rms_norm

        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = jnp.split(modulation, 6, axis=-1)
        x = x + gate_a * self.attention(
            _rms_norm(x) * (1 + scale_a) + shift_a, rope, mask, window_index=window_index
        )
        return x + gate_f * self.ffn(_rms_norm(x) * (1 + scale_f) + shift_f)


class OptimizedSlidingWindowTransformer(eqx.Module):
    """Unstacked inference `esmfold2.SlidingWindowTransformer` with pre-fused layers."""

    layers: tuple[OptimizedSlidingWindowLayer, ...]
    rope: eqx.Module

    @classmethod
    def from_transformer(cls, t) -> "OptimizedSlidingWindowTransformer":
        num_layers = t.layers.modulation.weight.shape[0]
        at_i = lambda tree, i: jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)
        layers = tuple(
            OptimizedSlidingWindowLayer(
                modulation=at_i(t.layers.modulation, i),
                attention=(
                    att
                    if isinstance(att := at_i(t.layers.attention, i), FusedSlidingWindowAttention)
                    else FusedSlidingWindowAttention.from_module(att)
                ),
                ffn=(
                    ffn
                    if isinstance(ffn := at_i(t.layers.ffn, i), FusedSwiGLU)
                    else FusedSwiGLU.from_swiglu(ffn)
                ),
            )
            for i in range(num_layers)
        )
        return cls(layers=layers, rope=t.rope)

    def modulations(self, c: Float[Array, "N Ca"]) -> tuple[Float[Array, "N 6Ca"], ...]:
        sc = jax.nn.silu(c)
        return tuple(layer.modulation(sc) for layer in self.layers)

    def window_index(self, mask: Bool[Array, " N"]):
        return self.layers[0].attention.window_index(mask)

    def __call__(self, x, modulations, rope, mask, *, window_index=None):
        if window_index is None:
            window_index = self.window_index(mask)
        mod_tuple = (
            modulations
            if isinstance(modulations, tuple)
            else tuple(modulations[i] for i in range(len(self.layers)))
        )

        @jax.checkpoint
        def step(x, layer, modulation):
            return keep_dtypes(layer(x, modulation, rope, mask, window_index=window_index), x)

        for layer, mod in zip(self.layers, mod_tuple):
            x = step(x, layer, mod)
        return x


# ---------------------------------------------------------------------------
# Pure pytree rewrite pipeline
# ---------------------------------------------------------------------------


def _num_stacked_layers(layers: eqx.Module) -> int:
    arrays = jax.tree.leaves(eqx.filter(layers, eqx.is_array))
    return arrays[0].shape[0] if arrays else 1


def _rewrite_bottom_up[M](module: M, fn) -> M:
    """Apply `fn` to every `eqx.Module` node in `module` bottom-up (children first)."""
    match module:
        case eqx.Module():
            changes = {}
            for f in dataclasses.fields(module):
                val = getattr(module, f.name)
                new_val = _rewrite_bottom_up(val, fn)
                if new_val is not val:
                    changes[f.name] = new_val
            out = dataclasses.replace(module, **changes) if changes else module
            return fn(out)
        case tuple():
            return tuple(_rewrite_bottom_up(x, fn) for x in module)
        case list():
            return [_rewrite_bottom_up(x, fn) for x in module]
        case dict():
            return {k: _rewrite_bottom_up(v, fn) for k, v in module.items()}
        case _:
            return module


def fuse_projections[M: eqx.Module](model: M, *, use_hopper: bool = False) -> M:
    """Replace modules with lean, projection-fused inference equivalents (zero duplicate weights)."""
    from jfold.models.esmfold2 import ClampedOuterProductMean, SlidingWindowTransformer
    from jfold.models.opendde import StructuralDiffusion

    def rewrite(node: eqx.Module) -> eqx.Module:
        match node:
            case DiffusionTransformer(
                layers=DiffusionTransformerLayer(
                    attention=ConditionedAttention(),
                    transition=ConditionedTransition(),
                )
            ):
                return OptimizedDiffusionTransformer.from_transformer(node, use_hopper=use_hopper)
            case SlidingWindowTransformer():
                return OptimizedSlidingWindowTransformer.from_transformer(node)
            case TriangleAttention(
                flash=True,
                attention=Attention(linear_g=Linear(), linear_q=Linear(compute_dtype="bfloat16")),
            ):
                return FusedTriangleAttention.from_module(node, use_hopper=use_hopper)
            case Transition():
                return FusedTransition.from_transition(node)
            case SwiGLU():
                return FusedSwiGLU.from_swiglu(node)
            case PairWeightedAveraging():
                return FusedPairWeightedAveraging.from_module(node)
            case OuterProductMean():
                return FusedOuterProductMean.from_module(node, "boltz")
            case ProjectedOuterProductMean():
                return FusedOuterProductMean.from_module(node, "projected")
            case ClampedOuterProductMean():
                return FusedOuterProductMean.from_module(node, "clamped")
            case PairformerStack(layers=layers):
                return dataclasses.replace(node, unroll=min(_num_stacked_layers(layers), 8))
            case MSAModule(layers=layers) if layers is not None:
                return dataclasses.replace(node, unroll=min(_num_stacked_layers(layers), 4))
            case StructuralDiffusion() if use_hopper:
                return dataclasses.replace(node, pad_refiner=True)
            case _:
                return node

    return _rewrite_bottom_up(model, rewrite)


def bind_hopper_kernels[M: eqx.Module](model: M, *, fp8: bool = False) -> M:
    """Bind Hopper (SM90) Mosaic GPU BF16 or FP8 kernels to eligible trunk/pair modules."""
    from jfold.blocks.denoiser import DiffusionConditioning
    from jfold.models.esmfold2 import ESMCLayer

    def convert_transition(t: eqx.Module, *, allow_fp8: bool) -> eqx.Module:
        match t:
            case Transition(linear_a=Linear(compute_dtype="bfloat16")) if allow_fp8:
                return FP8Transition.from_transition(t)
            case Transition(linear_a=Linear(compute_dtype="bfloat16")):
                return HopperTransition.from_transition(t)
            case Transition():
                return FusedTransition.from_transition(t)
            case _:
                return t

    def walk(node):
        match node:
            case SingleUpdate(attention=att, transition=tr, post_norm=pn):
                # Single-track transitions have M = T (< 4096); keep as lean BF16 FusedTransition.
                return dataclasses.replace(
                    node,
                    attention=walk(att),
                    transition=(
                        FusedTransition.from_transition(tr) if isinstance(tr, Transition) else tr
                    ),
                    post_norm=walk(pn),
                )
            case ESMCLayer(transition=tr):
                return dataclasses.replace(
                    node,
                    transition=(
                        FusedTransition.from_transition(tr) if isinstance(tr, Transition) else tr
                    ),
                )
            case DiffusionConditioning(transitions_z=tz, transitions_s=ts):
                return dataclasses.replace(
                    node,
                    transitions_z=tuple(convert_transition(t, allow_fp8=False) for t in tz),
                    transitions_s=tuple(
                        FusedTransition.from_transition(t) if isinstance(t, Transition) else t
                        for t in ts
                    ),
                )
            case TriangleMultiplication(linear_p=Linear(compute_dtype="bfloat16")):
                return (
                    FP8TriangleMultiplication.from_module(node)
                    if fp8
                    else HopperTriangleMultiplication.from_module(node)
                )
            case TriangleAttention(
                flash=True,
                attention=Attention(linear_g=Linear(), linear_q=Linear(compute_dtype="bfloat16")),
            ):
                return (
                    FP8TriangleAttention.from_module(node)
                    if fp8
                    else FusedTriangleAttention.from_module(node, use_hopper=True)
                )
            case FusedTriangleAttention() if fp8:
                return FP8TriangleAttention.from_module(node)
            case Transition():
                return convert_transition(node, allow_fp8=fp8)
            case eqx.Module():
                changes = {}
                for f in dataclasses.fields(node):
                    val = getattr(node, f.name)
                    new_val = walk(val)
                    if new_val is not val:
                        changes[f.name] = new_val
                return dataclasses.replace(node, **changes) if changes else node
            case tuple():
                return tuple(walk(x) for x in node)
            case list():
                return [walk(x) for x in node]
            case dict():
                return {k: walk(v) for k, v in node.items()}
            case _:
                return node

    return walk(model)


def accelerate[M: eqx.Module](
    model: M,
    *,
    precision: Literal["fp32", "bf16", "fp8"] = "bf16",
    kernels: Literal["auto", "jax", "mosaic_gpu", "hopper", "blackwell"] = "auto",
) -> M:
    """Return an accelerated copy of `model` with fused modules and zero duplicate weights.

    `precision="fp32"` and `precision="bf16"` remain differentiable with `jax.grad` (e.g. for
    gradient-based design); `precision="fp8"` is forward-only.

    Args:
        model: A `StructureModel` or any `jfold` submodule.
        precision: Compute and weight precision:
            - `"fp32"`: Keep float32 weights/compute; fuse parallel GEMMs & unstack diffusion.
            - `"bf16"`: Autocast trunk, diffusion, and confidence to bfloat16 + flash attention
              (keeping 3D coordinate boundaries and confidence readouts in float32).
            - `"fp8"`: Same as `"bf16"`, plus forward-only `float8_e4m3fn` trunk
              `TriangleMultiplication`, `TriangleAttention` QKVG, and pair/MSA `Transition`
              up-projections.
        kernels: Kernel backend:
            - `"auto"`: Use Mosaic GPU kernels on Hopper (SM90) / Blackwell (SM100), else pure JAX.
            - `"jax"`: Pure JAX + cuDNN flash attention only (portable across all GPUs/TPUs/CPUs).
            - `"mosaic_gpu"` (or `"hopper"` / `"blackwell"`): Bind Mosaic GPU kernels (auto-falls
              back cleanly when unsupported).
    """
    if precision not in ("fp32", "bf16", "fp8"):
        raise ValueError(f"precision must be 'fp32', 'bf16', or 'fp8', got {precision!r}")
    if kernels not in ("auto", "jax", "mosaic_gpu", "hopper", "blackwell"):
        raise ValueError(
            f"kernels must be 'auto', 'jax', 'mosaic_gpu', 'hopper', or 'blackwell', got {kernels!r}"
        )
    if precision == "fp8" and kernels == "jax":
        raise ValueError(
            "precision='fp8' requires Mosaic GPU kernels (kernels='auto' or 'mosaic_gpu')"
        )

    use_mgpu = is_mosaic_gpu() if kernels == "auto" else (kernels != "jax")
    if precision == "fp32":
        return fuse_projections(model, use_hopper=False)

    model = autocast(
        model,
        "bfloat16",
        flash=True,
        cast_weights=True,
        diffusion=True,
        confidence=True,
    )
    use_fp8 = precision == "fp8"
    if use_mgpu or use_fp8:
        if isinstance(model, StructureModel):
            model = dataclasses.replace(
                model,
                trunk_init=bind_hopper_kernels(model.trunk_init, fp8=False),
                trunk=bind_hopper_kernels(model.trunk, fp8=use_fp8),
                diffusion=None
                if model.diffusion is None
                else bind_hopper_kernels(model.diffusion, fp8=False),
                confidence=None
                if model.confidence is None
                else bind_hopper_kernels(model.confidence, fp8=False),
            )
        else:
            model = bind_hopper_kernels(model, fp8=use_fp8)
    return fuse_projections(model, use_hopper=use_mgpu)
