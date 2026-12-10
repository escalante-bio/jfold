"""Basic layers shared by every block. A module whose only randomness is dropout accepts
`key=None` while dropout is off, which is the default."""

import dataclasses
from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, PRNGKeyArray

FLASH_ALIGN = 16  # cuDNN's backward pass needs sequence lengths that are multiples of 16


class Linear(eqx.Module):
    """Compute `x @ weight.T + bias`, with the weight in torch's `[out, in]` layout.

    With a `compute_dtype` such as `"bfloat16"`, compute as `torch.autocast` does: cast the
    input and weights to it, accumulate in float32, and return the result in it."""

    weight: Float[Array, "out in"]
    bias: Float[Array, " out"] | None = None
    compute_dtype: str | None = eqx.field(static=True, default=None)

    def __call__(self, x: Float[Array, "... in"]) -> Float[Array, "... out"]:
        if self.compute_dtype is None:
            y = jnp.einsum("...i,oi->...o", x, self.weight)
            return y if self.bias is None else y + self.bias
        dtype = jnp.dtype(self.compute_dtype)
        y = jnp.einsum(
            "...i,oi->...o",
            x.astype(dtype),
            self.weight.astype(dtype),
            preferred_element_type=jnp.float32,
        )
        return (y if self.bias is None else y + self.bias).astype(dtype)


def with_compute_dtype[M](module: M, dtype: str | None, *, cast_weights: bool = False) -> M:
    """Return `module` with every `Linear` computing in `dtype` (see `Linear`), or in the
    dtype of its inputs and weights if None. With `cast_weights`, also store each `Linear`'s
    weight in `dtype`."""
    is_linear = lambda x: isinstance(x, Linear)

    def convert(x):
        if not is_linear(x):
            return x
        if cast_weights and dtype is not None:
            return dataclasses.replace(
                x, weight=x.weight.astype(jnp.dtype(dtype)), compute_dtype=dtype
            )
        return dataclasses.replace(x, compute_dtype=dtype)

    return jax.tree.map(convert, module, is_leaf=is_linear)


def fuse_linears(*linears: Linear) -> Linear:
    """Combine `Linear` layers that share an input into one projection along the output axis.

    Works on both unstacked `[out, in]` and stacked `[..., out, in]` weights."""
    weight = jnp.concatenate([layer.weight for layer in linears], axis=-2)
    present_biases = [layer.bias for layer in linears if layer.bias is not None]
    if present_biases:
        bias_dtype = jnp.result_type(*(b.dtype for b in present_biases))
        biases = [
            layer.bias.astype(bias_dtype)
            if layer.bias is not None
            else jnp.zeros(layer.weight.shape[:-1], dtype=bias_dtype)
            for layer in linears
        ]
        # Barrier prevents XLA's GPU Triton GEMM fusion from trying to tile a concatenated bias
        # whose sub-operand width does not divide the Triton tile size (e.g. 768 % 1024 != 0).
        bias = jax.lax.optimization_barrier(jnp.concatenate(biases, axis=-1))
    else:
        bias = None
    return Linear(weight=weight, bias=bias, compute_dtype=linears[0].compute_dtype)


def split_fused(y: Float[Array, "... out"], *linears: Linear) -> list[Float[Array, "..."]]:
    """Split the output of `fuse_linears(*linears)(x)` back into per-linear outputs."""
    splits = np.cumsum([layer.weight.shape[-2] for layer in linears[:-1]]).tolist()
    return jnp.split(y, splits, axis=-1)


def at_least_float32(x: Array) -> Array:
    """Return `x` in float32 if it is in a narrower floating type, such as bfloat16."""
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def softmax(x: Float[Array, "..."], axis: int = -1) -> Float[Array, "..."]:
    """Softmax computed in at least float32, as `torch.autocast` does."""
    return jax.nn.softmax(at_least_float32(x), axis=axis)


class LayerNorm(eqx.Module):
    """Layer norm over the last axis, with an optional scale and offset, computed in at
    least float32 and returned in the input's dtype, as upstream's layer norms do."""

    weight: Float[Array, " d"] | None
    bias: Float[Array, " d"] | None
    eps: float = eqx.field(static=True, default=1e-5)
    mosaic_gpu: bool = eqx.field(static=True, default=False)

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        if self.mosaic_gpu and x.dtype == jnp.bfloat16:
            from jfold.mosaic_gpu import can_use_triton_layer_norm, layer_norm

            if can_use_triton_layer_norm(x):
                return layer_norm(x, self.weight, self.bias, eps=self.eps)
        dtype = x.dtype
        x = jax.nn.standardize(at_least_float32(x), epsilon=self.eps, algorithm="stable")
        if self.weight is not None:
            x = x * self.weight
        if self.bias is not None:
            x = x + self.bias
        return x.astype(dtype)


def to_float32[T](tree: T) -> T:
    """Cast the floating arrays of `tree` to at least float32."""
    return jax.tree.map(lambda x: at_least_float32(x) if eqx.is_inexact_array(x) else x, tree)


def keep_dtypes[T](new: T, old: T) -> T:
    """Cast the arrays of `new` to the dtypes of the matching arrays of `old`, so a loop
    carry keeps its dtype: a bfloat16 residual stream stays bfloat16, as under
    `torch.autocast`."""
    return jax.tree.map(lambda n, o: n.astype(o.dtype) if eqx.is_array(o) else n, new, old)


class Attention(eqx.Module):
    """Return gated multi-head attention
    `linear_o(softmax(q kᵀ / √c + bias) v * sigmoid(linear_g(q_x)))` over the keys in
    `key_mask`. With `flash`, attention runs with cuDNN's flash attention in bfloat16."""

    linear_q: Linear
    linear_k: Linear
    linear_v: Linear
    linear_g: Linear
    linear_o: Linear
    num_heads: int = eqx.field(static=True)
    flash: bool = eqx.field(static=True, default=False)

    def __call__(
        self,
        q_x: Float[Array, "q d"],
        kv_x: Float[Array, "k d"],
        bias: Float[Array, "heads q k"] | None,
        key_mask: Bool[Array, " k"] | None = None,
    ) -> Float[Array, "q d"]:
        return self._attend(
            self.linear_q(q_x),
            self.linear_k(kv_x),
            self.linear_v(kv_x),
            self.linear_g(q_x),
            bias,
            key_mask,
        )

    def _attend(
        self,
        q: Float[Array, "q d"],
        k: Float[Array, "k d"],
        v: Float[Array, "k d"],
        g: Float[Array, "q d"],
        bias: Float[Array, "heads q k"] | None,
        key_mask: Bool[Array, " k"] | None,
    ) -> Float[Array, "q d"]:
        if self.flash:
            q_len, k_len = q.shape[0], k.shape[0]
            q_h = self._heads(q).astype(jnp.bfloat16)
            k_h = self._heads(k).astype(jnp.bfloat16)
            v_h = self._heads(v).astype(jnp.bfloat16)
            head_dim = q_h.shape[-1]
            use_cudnn = head_dim % 8 == 0 and head_dim <= 128
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            if use_cudnn:
                q_pad, k_pad = -q_len % FLASH_ALIGN, -k_len % FLASH_ALIGN
                if q_pad:
                    q_h = jnp.pad(q_h, [(0, q_pad), (0, 0), (0, 0)])
                if k_pad:
                    k_h = jnp.pad(k_h, [(0, k_pad), (0, 0), (0, 0)])
                    v_h = jnp.pad(v_h, [(0, k_pad), (0, 0), (0, 0)])
                if bias is not None:
                    b = bias.astype(jnp.bfloat16)
                    if q_pad or k_pad:
                        b = jnp.pad(b, [(0, 0), (0, q_pad), (0, k_pad)])
                    if key_mask is not None:
                        km = jnp.pad(key_mask, (0, k_pad)) if k_pad else key_mask
                        b = jnp.where(km[None, None, :], b, min_bias)
                    elif k_pad:
                        b = b.at[:, :, k_len:].set(min_bias)
                elif key_mask is not None or k_pad:
                    km = (
                        jnp.pad(key_mask, (0, k_pad))
                        if key_mask is not None
                        else jnp.arange(k_len + k_pad) < k_len
                    )
                    b = jnp.where(km[None, None, :], jnp.bfloat16(0.0), min_bias)
                else:
                    b = None
                o = jax.nn.dot_product_attention(q_h, k_h, v_h, bias=b, implementation="cudnn")
                if q_pad:
                    o = o[:q_len]
            else:
                b = None if bias is None else bias.astype(jnp.bfloat16)
                mask = None if key_mask is None else key_mask[None, None, :]
                o = jax.nn.dot_product_attention(q_h, k_h, v_h, bias=b, mask=mask)
            o = o * self._heads(jax.nn.sigmoid(g)).astype(o.dtype)
            return self.linear_o(o.reshape(*o.shape[:-2], -1))
        # In at least float32, as upstream's attention does even under autocast.
        q_h, k_h, v_h, bias_f = to_float32((self._heads(q), self._heads(k), self._heads(v), bias))
        mask = None if key_mask is None else key_mask[None, None, :]
        o = jax.nn.dot_product_attention(q_h, k_h, v_h, bias=bias_f, mask=mask)
        o = o * self._heads(jax.nn.sigmoid(g))
        return self.linear_o(o.reshape(*o.shape[:-2], -1))

    def _heads(self, x: Float[Array, "n d"]) -> Float[Array, "n heads c"]:
        return x.reshape(*x.shape[:-1], self.num_heads, -1)


class PairBias(eqx.Module):
    """Compute the per-head attention bias `linear(norm(z))`, with heads first."""

    norm: LayerNorm
    linear: Linear  # Cz -> heads

    def __call__(self, z: Float[Array, "q k Cz"]) -> Float[Array, "heads q k"]:
        return jnp.moveaxis(self.linear(self.norm(z)), -1, 0)


class FP8Weight(eqx.Module):
    """Channel-wise `float8_e4m3fn`-quantized linear weight + `float32` scale, precomputed once
    at model-transform time for Hopper FP8 trunk inference."""

    weight: Array  # [..., out, in] float8_e4m3fn
    scale: Float[Array, "... out"]  # float32
    bias: Float[Array, "... out"] | None = None

    @classmethod
    def from_linear(cls, linear: Linear) -> "FP8Weight":
        from jfold.mosaic_gpu import quantize_fp8_channel

        wq, sc = quantize_fp8_channel(linear.weight)
        return cls(weight=wq, scale=sc, bias=linear.bias)


class Transition(eqx.Module):
    """Apply a layer norm and then a SwiGLU MLP, as in AF3 Algorithm 11."""

    norm: LayerNorm
    linear_a: Linear
    linear_b: Linear
    linear_out: Linear
    mosaic_gpu: bool = eqx.field(static=True, default=False)
    fused_ab: Linear | None = None
    fp8_a: FP8Weight | None = None
    fp8_b: FP8Weight | None = None

    def _precompute_inference(self, mosaic_gpu: bool, *, fp8: bool = False) -> "Transition":
        use_fp8 = fp8 and mosaic_gpu and self.linear_a.compute_dtype == "bfloat16"
        return dataclasses.replace(
            self,
            fused_ab=fuse_linears(self.linear_a, self.linear_b) if mosaic_gpu else None,
            fp8_a=FP8Weight.from_linear(self.linear_a) if use_fp8 else None,
            fp8_b=FP8Weight.from_linear(self.linear_b) if use_fp8 else None,
        )

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        if (
            self.fp8_a is not None
            and self.fp8_b is not None
            and self.mosaic_gpu
            and self.linear_a.compute_dtype == "bfloat16"
        ):
            from jfold.mosaic_gpu import can_use_mgpu_fp8, gated_projection_fp8, layer_norm_fp8

            x_bf16 = x.astype(jnp.bfloat16)
            if x_bf16.size // x_bf16.shape[-1] >= 4096 and self.linear_a.weight.shape[-1] >= 128:
                xq, xsc = layer_norm_fp8(
                    x_bf16,
                    self.norm.weight,
                    self.norm.bias,
                    eps=self.norm.eps,
                    use_triton=self.norm.mosaic_gpu,
                )
                if can_use_mgpu_fp8(xq, self.fp8_a.weight, self.fp8_b.weight):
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
        x = self.norm(x)
        if self.mosaic_gpu and self.linear_a.compute_dtype == "bfloat16":
            from jfold.mosaic_gpu import can_use_mgpu, gated_projection

            x_bf16 = x.astype(jnp.bfloat16)
            if can_use_mgpu(x_bf16, self.linear_a.weight, self.linear_b.weight):
                h = gated_projection(
                    x_bf16,
                    self.linear_a.weight,
                    self.linear_b.weight,
                    ba=self.linear_a.bias,
                    bb=self.linear_b.bias,
                    mode="silu",
                )
                return self.linear_out(h)
        if self.fused_ab is not None:
            a, b = split_fused(self.fused_ab(x), self.linear_a, self.linear_b)
            return self.linear_out(jax.nn.silu(a) * b)
        return self.linear_out(jax.nn.silu(self.linear_a(x)) * self.linear_b(x))


class SwiGLU(eqx.Module):
    """Return `linear_out(silu(linear_a(x)) * linear_b(x))`."""

    linear_a: Linear
    linear_b: Linear
    linear_out: Linear
    mosaic_gpu: bool = eqx.field(static=True, default=False)
    fused_ab: Linear | None = None

    def _precompute_inference(self, mosaic_gpu: bool) -> "SwiGLU":
        return dataclasses.replace(
            self,
            fused_ab=fuse_linears(self.linear_a, self.linear_b) if mosaic_gpu else None,
        )

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... o"]:
        if self.mosaic_gpu and self.linear_a.compute_dtype == "bfloat16":
            from jfold.mosaic_gpu import can_use_mgpu, gated_projection

            x_bf16 = x.astype(jnp.bfloat16)
            if can_use_mgpu(x_bf16, self.linear_a.weight, self.linear_b.weight):
                h = gated_projection(
                    x_bf16,
                    self.linear_a.weight,
                    self.linear_b.weight,
                    ba=self.linear_a.bias,
                    bb=self.linear_b.bias,
                    mode="silu",
                )
                return self.linear_out(h)
        if self.fused_ab is not None:
            a, b = split_fused(self.fused_ab(x), self.linear_a, self.linear_b)
            return self.linear_out(jax.nn.silu(a) * b)
        return self.linear_out(jax.nn.silu(self.linear_a(x)) * self.linear_b(x))


class NormLinear(eqx.Module):
    """Return `linear(norm(x))`."""

    norm: LayerNorm
    linear: Linear

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... e"]:
        return self.linear(self.norm(x))


class SinglesToPair(eqx.Module):
    """Return `z_ij = linear_i(s_i) + linear_j(s_j)`, plus
    `product_out(product_i(s_i) * product_j(s_j))` if set."""

    linear_i: Linear
    linear_j: Linear
    product_i: Linear | None = None
    product_j: Linear | None = None
    product_out: Linear | None = None

    def __call__(self, s: Float[Array, "T C"]) -> Float[Array, "T T Cz"]:
        z = self.linear_i(s)[:, None] + self.linear_j(s)[None, :]
        if self.product_out is not None:
            z = z + self.product_out(self.product_i(s)[:, None] * self.product_j(s)[None, :])
        return z


class ReluMLP(eqx.Module):
    """Apply `x = linear(relu(x))` for each linear layer in turn."""

    layers: tuple[Linear, ...]

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        for layer in self.layers:
            x = layer(jax.nn.relu(x))
        return x


class ReluMLP2(eqx.Module):
    """Return `linear_out(relu(linear_in(x)))`."""

    linear_in: Linear
    linear_out: Linear

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... e"]:
        return self.linear_out(jax.nn.relu(self.linear_in(x)))


class Dropout(eqx.Module):
    """Dropout with its mask shared along `shared_axes`, active only once
    `eqx.nn.inference_mode(model, False)` sets `inference` to False."""

    rate: float = eqx.field(static=True)
    shared_axes: tuple[int, ...] = eqx.field(static=True)
    inference: bool = True

    def __call__(
        self, x: Float[Array, "..."], *, key: PRNGKeyArray | None = None
    ) -> Float[Array, "..."]:
        if self.inference or self.rate == 0:
            return x
        if key is None:
            raise ValueError("dropout is on (`inference=False`) and needs a key")
        shape = tuple(1 if i in self.shared_axes else d for i, d in enumerate(x.shape))
        keep = jax.random.bernoulli(key, 1 - self.rate, shape)
        return jnp.where(keep, x / (1 - self.rate), 0)


def split_key(key: PRNGKeyArray | None, num: int = 2) -> tuple[PRNGKeyArray | None, ...]:
    """Split `key` into `num` keys, or return `num` Nones if `key` is None."""
    if key is None:
        return (None,) * num
    return tuple(jax.random.split(key, num))


def stack[M: eqx.Module](layers: Sequence[M]) -> M:
    """Stack identical layers into one module with a leading layer axis, taking non-array
    fields from the first layer."""
    return jax.tree.map(lambda *xs: jnp.stack(xs) if eqx.is_array(xs[0]) else xs[0], *layers)


def scan_layers[C, M: eqx.Module](
    f: Callable[[M, C, PRNGKeyArray | None], C],
    carry: C,
    layers: M,
    *,
    key: PRNGKeyArray | None = None,
    unroll: int | bool = 1,
) -> C:
    """Apply `f(layer, carry, key)` for each layer of a stacked module, with a key per
    layer and activations recomputed on the backward pass."""
    arrays, static = eqx.partition(layers, eqx.is_array)
    num_layers = jax.tree.leaves(arrays)[0].shape[0]
    keys = None if key is None else jax.random.split(key, num_layers)

    @jax.checkpoint
    def body(carry, layer_and_key):
        layer, k = layer_and_key
        return keep_dtypes(f(eqx.combine(layer, static), carry, k), carry), None

    return jax.lax.scan(body, carry, (arrays, keys), unroll=unroll)[0]
