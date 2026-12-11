"""Hopper (SM90) FP8 (float8_e4m3fn) quantization, cuBLASLt matmul, and fused LayerNorm->FP8."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Float

from jfold.kernels.common import E4M3_MAX, HAS_TRITON, is_mosaic_gpu, pl, pltriton


def quantize_fp8_channel(weight: Float[Array, "... O K"]) -> tuple[Array, Float[Array, "... O"]]:
    """Quantize `weight` channel-wise (along axis `-1`) into `(float8_e4m3fn, float32 scale)`."""
    wf = weight.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(wf), axis=-1), jnp.float32(1e-12))
    scale = amax * (1.0 / E4M3_MAX)
    return (wf / scale[..., None]).astype(jnp.float8_e4m3fn), scale


def fp8_matmul(
    x_q: Array,
    x_scale: Float[Array, "..."],
    w_q: Array,
    w_scale: Float[Array, " O"],
    bias: Float[Array, " O"] | None = None,
    *,
    out_dtype=jnp.bfloat16,
) -> Array:
    """Compute `(x_q @ w_q.T) * (x_scale * w_scale) + bias` via Hopper cuBLASLt FP8."""
    y = jnp.einsum("...i,oi->...o", x_q, w_q, preferred_element_type=jnp.bfloat16)
    y = y.astype(jnp.float32) * (x_scale[..., None] * w_scale)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(out_dtype)


def _ref_layer_norm_fp8_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> tuple[Array, Float[Array, " M"]]:
    y = jax.nn.standardize(x.astype(jnp.float32), epsilon=eps, algorithm="stable")
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1), jnp.float32(1e-12))
    scale = amax * (1.0 / E4M3_MAX)
    return (y / scale[:, None]).astype(jnp.float8_e4m3fn), scale


def _launch_triton_layer_norm_fp8_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> tuple[Array, Float[Array, " M"]]:
    m, c = x.shape
    block_m = 16 if c == 128 else 4
    m_pad = -m % block_m
    if m_pad:
        x = jnp.pad(x, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad
    w_f32 = None if weight is None else weight.astype(jnp.float32)
    b_f32 = None if bias is None else bias.astype(jnp.float32)

    def kernel(x_ref, w_ref, b_ref, out_ref, scale_ref):
        xv = x_ref[...].astype(jnp.float32)
        mean = jnp.sum(xv, axis=-1, keepdims=True) * (1.0 / c)
        d = xv - mean
        var = jnp.sum(d * d, axis=-1, keepdims=True) * (1.0 / c)
        y = d * lax.rsqrt(var + eps)
        if w_ref is not None:
            y = y * w_ref[...][None, :]
        if b_ref is not None:
            y = y + b_ref[...][None, :]
        amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1), jnp.float32(1e-12))
        sc = amax * (1.0 / E4M3_MAX)
        scale_ref[...] = sc
        out_ref[...] = (y / sc[:, None]).astype(jnp.float8_e4m3fn)

    yq, sc = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m_padded, c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((m_padded,), jnp.float32),
        ),
        in_specs=[
            pl.BlockSpec((block_m, c), lambda i: (i, 0)),
            None if w_f32 is None else pl.BlockSpec((c,), lambda i: (0,)),
            None if b_f32 is None else pl.BlockSpec((c,), lambda i: (0,)),
        ],
        out_specs=(
            pl.BlockSpec((block_m, c), lambda i: (i, 0)),
            pl.BlockSpec((block_m,), lambda i: (i,)),
        ),
        grid=(m_padded // block_m,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(x, w_f32, b_f32)
    return (yq[:m], sc[:m]) if m_pad else (yq, sc)


@functools.lru_cache(maxsize=16)
def _make_triton_ln_fp8_op(eps: float):
    @jax.custom_batching.custom_vmap
    def primal(x, weight, bias):
        return _launch_triton_layer_norm_fp8_2d(x, weight, bias, eps=eps)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x, weight, bias):
        b_x, b_w, b_b = in_batched
        if not (b_w or b_b):
            x_b = x if b_x else jnp.broadcast_to(x, (axis_size, *x.shape))
            m = x_b.shape[1]
            yq, sc = primal(x_b.reshape(axis_size * m, x_b.shape[2]), weight, bias)
            return (yq.reshape(axis_size, m, -1), sc.reshape(axis_size, m)), (True, True)
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(functools.partial(_ref_layer_norm_fp8_2d, eps=eps), in_axes=in_axes)(
                x, weight, bias
            ),
            (True, True),
        )

    return primal


def can_use_triton_layer_norm(x: Array) -> bool:
    """Return True if the fused Pallas Triton LayerNorm->FP8 kernel handles `x`."""
    if not (HAS_TRITON and is_mosaic_gpu()):
        return False
    if x.dtype != jnp.bfloat16 or x.ndim < 2:
        return False
    c = x.shape[-1]
    return c in (128, 256, 512, 1024) and (x.size // c) >= 16384


def layer_norm_fp8(
    x: Float[Array, "... C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> tuple[Array, Float[Array, "..."]]:
    """Compute LayerNorm and row-wise `float8_e4m3fn` quantization in a single fused kernel."""
    lead, c = x.shape[:-1], x.shape[-1]
    if use_triton and can_use_triton_layer_norm(x):
        yq, sc = _make_triton_ln_fp8_op(float(eps))(x.reshape(-1, c), weight, bias)
        return yq.reshape(*lead, c), sc.reshape(*lead)
    yq, sc = _ref_layer_norm_fp8_2d(x.reshape(-1, c), weight, bias, eps=eps)
    return yq.reshape(*lead, c), sc.reshape(*lead)
