"""Basic layers shared by every block. A module whose only randomness is dropout accepts
`key=None` while dropout is off, which is the default."""

import dataclasses
from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray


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

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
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
    `key_mask`."""

    linear_q: Linear
    linear_k: Linear
    linear_v: Linear
    linear_g: Linear
    linear_o: Linear
    num_heads: int = eqx.field(static=True)

    def __call__(
        self,
        q_x: Float[Array, "q d"],
        kv_x: Float[Array, "k d"],
        bias: Float[Array, "heads q k"] | None,
        key_mask: Bool[Array, " k"],
    ) -> Float[Array, "q d"]:
        # In at least float32, as upstream's attention does even under autocast.
        q, k, v, bias = to_float32(
            (
                self._heads(self.linear_q(q_x)),
                self._heads(self.linear_k(kv_x)),
                self._heads(self.linear_v(kv_x)),
                bias,
            )
        )
        o = jax.nn.dot_product_attention(q, k, v, bias=bias, mask=key_mask[None, None, :])
        o = o * self._heads(jax.nn.sigmoid(self.linear_g(q_x)))
        return self.linear_o(o.reshape(*o.shape[:-2], -1))

    def _heads(self, x: Float[Array, "n d"]) -> Float[Array, "n heads c"]:
        return x.reshape(*x.shape[:-1], self.num_heads, -1)


class PairBias(eqx.Module):
    """Compute the per-head attention bias `linear(norm(z))`, with heads first."""

    norm: LayerNorm
    linear: Linear  # Cz -> heads

    def __call__(self, z: Float[Array, "q k Cz"]) -> Float[Array, "heads q k"]:
        return jnp.moveaxis(self.linear(self.norm(z)), -1, 0)


class Transition(eqx.Module):
    """Apply a layer norm and then a SwiGLU MLP, as in AF3 Algorithm 11."""

    norm: LayerNorm
    linear_a: Linear
    linear_b: Linear
    linear_out: Linear

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        x = self.norm(x)
        return self.linear_out(jax.nn.silu(self.linear_a(x)) * self.linear_b(x))


class SwiGLU(eqx.Module):
    """Return `linear_out(silu(linear_a(x)) * linear_b(x))`."""

    linear_a: Linear
    linear_b: Linear
    linear_out: Linear

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... o"]:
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

    return jax.lax.scan(body, carry, (arrays, keys))[0]
