"""The diffusion transformer of AF3 Algorithms 23-26, which runs over tokens or, with
`LocalAttention`, over atoms in windows."""

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox.nn import Identity
from jaxtyping import Array, Bool, Float

from jfold.blocks.windows import LocalAttention, Windows
from jfold.nn import Attention, LayerNorm, Linear, PairBias, at_least_float32, scan_layers


class AdaLN(eqx.Module):
    """Adaptive layer norm from AF3 Algorithm 26, which normalizes `a` and then scales and
    shifts it by projections of `s`."""

    norm_a: LayerNorm  # no scale or offset
    norm_s: LayerNorm
    linear_scale: Linear
    linear_shift: Linear

    def __call__(self, a: Float[Array, "N Ca"], s: Float[Array, "N Cs"]) -> Float[Array, "N Ca"]:
        s = self.norm_s(s)
        return jax.nn.sigmoid(self.linear_scale(s)) * self.norm_a(a) + self.linear_shift(s)


class RenormKeys(eqx.Module):
    """Compute keys and values with a second adaptive norm of the queries' normalized
    input, as in Protenix."""

    adaln: AdaLN

    def __call__(self, a, x, s):
        return self.adaln(x, s)


class SeparateKeys(eqx.Module):
    """Compute keys and values with their own adaptive norm of the input, as in
    OpenFold3."""

    adaln: AdaLN

    def __call__(self, a, x, s):
        return self.adaln(a, s)


class ConditionedAttention(eqx.Module):
    """Self-attention with pair bias, conditioned on `s` through an adaptive layer norm
    and an output gate (AF3 Algorithm 24)."""

    adaln: AdaLN
    attention: Attention | LocalAttention
    linear_gate: Linear  # Cs -> Ca
    keys: RenormKeys | SeparateKeys | None = None

    def __call__(
        self,
        a: Float[Array, "N Ca"],
        s: Float[Array, "N Cs"],
        bias: Float[Array, "heads ..."],
        mask: Bool[Array, " N"],
    ) -> Float[Array, "N Ca"]:
        x = self.adaln(a, s)
        kv = x if self.keys is None else self.keys(a, x, s)
        return jax.nn.sigmoid(self.linear_gate(s)) * self.attention(x, kv, bias, mask)


class ConditionedTransition(eqx.Module):
    """A SwiGLU transition conditioned on `s` (AF3 Algorithm 25)."""

    adaln: AdaLN
    linear_a: Linear
    linear_b: Linear
    linear_c: Linear | None  # Boltz multiplies in a third projection
    linear_out: Linear
    linear_gate: Linear  # Cs -> Ca

    def __call__(self, a: Float[Array, "N Ca"], s: Float[Array, "N Cs"]) -> Float[Array, "N Ca"]:
        x = self.adaln(a, s)
        b = jax.nn.silu(self.linear_a(x)) * self.linear_b(x)
        if self.linear_c is not None:
            b = b * self.linear_c(x)
        return jax.nn.sigmoid(self.linear_gate(s)) * self.linear_out(b)


class DiffusionTransformerLayer(eqx.Module):
    """One block of AF3 Algorithm 23."""

    attention: ConditionedAttention
    transition: ConditionedTransition
    post_norm: LayerNorm | Identity = eqx.field(default_factory=Identity)

    def __call__(
        self,
        a: Float[Array, "N Ca"],
        s: Float[Array, "N Cs"],
        bias: Float[Array, "heads ..."],
        mask: Bool[Array, " N"],
    ) -> Float[Array, "N Ca"]:
        a = a + self.attention(a, s, bias, mask)
        a = a + self.transition(a, s)
        return self.post_norm(a)


class DiffusionTransformer(eqx.Module):
    """The diffusion transformer of AF3 Algorithm 23, whose `pair_biases` depend only on
    the pair, so a sampler computes them once."""

    pair_bias: PairBias  # one per layer, stacked
    layers: DiffusionTransformerLayer  # stacked

    @property
    def windows(self) -> Windows:
        """Return the atom windows that an atom transformer's attention runs in."""
        return self.layers.attention.attention.windows

    def pair_biases(self, z: Float[Array, "... Cz"]) -> Float[Array, "layers heads ..."]:
        """Return every layer's `linear(norm(z))`. The layer norms all standardize `z` the
        same way, so `z` is standardized once and each layer's scale, offset and projection
        are folded into one weight and bias. This avoids a normalized copy of `z` per layer."""
        p = self.pair_bias
        x = jax.nn.standardize(at_least_float32(z), epsilon=p.norm.eps, algorithm="stable")
        weight = p.linear.weight  # [layers, heads, Cz]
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

    def __call__(
        self,
        a: Float[Array, "N Ca"],
        s: Float[Array, "N Cs"],
        biases: Float[Array, "layers heads ..."],
        mask: Bool[Array, " N"],
    ) -> Float[Array, "N Ca"]:
        def step(layer_and_bias, a, key):
            layer, bias = layer_and_bias
            return layer(a, s, bias, mask)

        return scan_layers(step, a, (self.layers, biases))
