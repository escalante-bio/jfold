"""The diffusion transformer of AF3 Algorithms 23-26, which runs over tokens or, with
`LocalAttention`, over atoms in windows."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox.nn import Identity
from jaxtyping import Array, Bool, Float, Int

from jfold.blocks.windows import LocalAttention, Windows
from jfold.nn import (
    Attention,
    LayerNorm,
    Linear,
    PairBias,
    at_least_float32,
    fuse_linears,
    scan_layers,
    split_fused,
)


class AdaLN(eqx.Module):
    """Adaptive layer norm from AF3 Algorithm 26, which normalizes `a` and then scales and
    shifts it by projections of `s`."""

    norm_a: LayerNorm  # no scale or offset
    norm_s: LayerNorm
    linear_scale: Linear
    linear_shift: Linear

    def modulations(self, s: Float[Array, "N Cs"]) -> tuple[Float[Array, "N Ca"], Float[Array, "N Ca"]]:
        """Return `(sigmoid(scale), shift)` computed from `s` in one fused projection."""
        scale, shift = split_fused(
            fuse_linears(self.linear_scale, self.linear_shift)(self.norm_s(s)),
            self.linear_scale,
            self.linear_shift,
        )
        return jax.nn.sigmoid(scale), shift

    def apply(
        self, a: Float[Array, "N Ca"], scale: Float[Array, "N Ca"], shift: Float[Array, "N Ca"]
    ) -> Float[Array, "N Ca"]:
        return scale * self.norm_a(a) + shift

    def __call__(self, a: Float[Array, "N Ca"], s: Float[Array, "N Cs"]) -> Float[Array, "N Ca"]:
        return self.apply(a, *self.modulations(s))


class LayerModulations(eqx.Module):
    """Per-layer AdaLN scales, shifts and output gates derived from the conditioning single."""

    attn_scale: Float[Array, "... Ca"]
    attn_shift: Float[Array, "... Ca"]
    keys_scale: Float[Array, "... Ca"] | None
    keys_shift: Float[Array, "... Ca"] | None
    trans_scale: Float[Array, "... Ca"]
    trans_shift: Float[Array, "... Ca"]
    attn_gate: Float[Array, "... Ca"]
    trans_gate: Float[Array, "... Ca"]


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
        linears = (
            (self.linear_a, self.linear_b, self.linear_c)
            if self.linear_c is not None
            else (self.linear_a, self.linear_b)
        )
        parts = split_fused(fuse_linears(*linears)(x), *linears)
        b = jax.nn.silu(parts[0]) * parts[1]
        if self.linear_c is not None:
            b = b * parts[2]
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

    def window_index(
        self, mask: Bool[Array, " N"]
    ) -> tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]]:
        """Return the precomputed window key indices and validity mask."""
        return self.windows.key_index(mask)

    def modulations(self, s: Float[Array, "N Cs"]) -> LayerModulations:
        """Compute every layer's AdaLN scales, shifts and output gates from `s` in parallel.

        For atom transformers, `s` (`atom_single`) is constant across denoising steps, so a
        sampler computes these once in `prepare`. For token transformers, computing them once
        before `scan_layers` batches the `s` projections across all layers and lets `jax.vmap`
        over samples share them."""
        att, trans = self.layers.attention, self.layers.transition
        att_ss = fuse_linears(att.adaln.linear_scale, att.adaln.linear_shift)
        keys_norm_s = None if att.keys is None else att.keys.adaln.norm_s
        keys_ss = (
            None
            if att.keys is None
            else fuse_linears(att.keys.adaln.linear_scale, att.keys.adaln.linear_shift)
        )
        trans_ss = fuse_linears(trans.adaln.linear_scale, trans.adaln.linear_shift)
        gates = fuse_linears(att.linear_gate, trans.linear_gate)

        packed = (att.adaln.norm_s, att_ss, keys_norm_s, keys_ss, trans.adaln.norm_s, trans_ss, gates)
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

        return jax.vmap(one_layer)(arrays)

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

    def prepare_token_biases(
        self,
        z: Float[Array, "T T Cz"],
        token_mask: Bool[Array, " T"],
        *,
        extra_bias: Float[Array, "... T T"] | None = None,
    ) -> tuple[Float[Array, "layers heads T T"], bool, bool]:
        """Compute and (when using flash attention) pre-mask per-layer token attention biases."""
        biases = self.pair_biases(z)
        if extra_bias is not None:
            biases = (biases + extra_bias).astype(biases.dtype)
        pre_masked = bool(self.layers.attention.attention.flash)
        if pre_masked:
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            biases = jnp.where(
                token_mask[None, None, None, :], biases.astype(jnp.bfloat16), min_bias
            )
        return biases, pre_masked, False

    def prepare_atom_biases(
        self,
        p: Float[Array, "NW queries keys Cp"],
        atom_mask: Bool[Array, " N"],
        window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]] | None = None,
    ) -> tuple[Float[Array, "layers heads NW queries keys"], bool, bool]:
        """Compute per-layer windowed atom attention biases."""
        del atom_mask, window_index
        return self.pair_biases(p), False, False

    def __call__(
        self,
        a: Float[Array, "N Ca"],
        s: Float[Array, "N Cs"],
        biases: Float[Array, "layers heads ..."],
        mask: Bool[Array, " N"],
        *,
        modulations: LayerModulations | None = None,
        window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]] | None = None,
        pre_masked: bool = False,
        bias_is_log2e: bool = False,
    ) -> Float[Array, "N Ca"]:
        del bias_is_log2e
        match self.layers:
            case DiffusionTransformerLayer(
                attention=ConditionedAttention() as att_m,
                transition=ConditionedTransition() as trans_m,
            ):
                pass
            case _:
                # Generic fallback for custom layer types (e.g. BioEmu2's ZeroConditioned* blocks).
                def generic_step(layer_and_bias, x, key):
                    layer, bias = layer_and_bias
                    return layer(x, s, bias, mask)

                return scan_layers(generic_step, a, (self.layers, biases))

        is_local = isinstance(att_m.attention, LocalAttention)
        attn = att_m.attention.attention if is_local else att_m.attention
        if is_local and window_index is None:
            window_index = att_m.attention.windows.key_index(mask)
        if modulations is None:
            modulations = self.modulations(s)

        if att_m.keys is None:
            qkvg = fuse_linears(attn.linear_q, attn.linear_k, attn.linear_v, attn.linear_g)
            qkv_splits = tuple(
                np.cumsum(
                    [l.weight.shape[-2] for l in (attn.linear_q, attn.linear_k, attn.linear_v)]
                ).tolist()
            )
            qg = kv = None
            qg_splits = kv_splits = ()
        else:
            qkvg = None
            qkv_splits = ()
            qg = fuse_linears(attn.linear_q, attn.linear_g)
            qg_splits = (attn.linear_q.weight.shape[-2],)
            kv = fuse_linears(attn.linear_k, attn.linear_v)
            kv_splits = (attn.linear_k.weight.shape[-2],)

        trans_linears = (
            (trans_m.linear_a, trans_m.linear_b, trans_m.linear_c)
            if trans_m.linear_c is not None
            else (trans_m.linear_a, trans_m.linear_b)
        )
        ab = fuse_linears(*trans_linears)
        ab_splits = tuple(np.cumsum([l.weight.shape[-2] for l in trans_linears[:-1]]).tolist())

        def step(item, a, key):
            layer, l_qkvg, l_qg, l_kv, l_ab, mod, bias = item
            x = layer.attention.adaln.apply(a, mod.attn_scale, mod.attn_shift)
            if l_qkvg is not None:
                q, k, v, g = jnp.split(l_qkvg(x), qkv_splits, axis=-1)
            else:
                kv_src = x if isinstance(layer.attention.keys, RenormKeys) else a
                kv_in = layer.attention.keys.adaln.apply(kv_src, mod.keys_scale, mod.keys_shift)
                q, g = jnp.split(l_qg(x), qg_splits, axis=-1)
                k, v = jnp.split(l_kv(kv_in), kv_splits, axis=-1)
            if is_local:
                att_out = layer.attention.attention._attend(
                    q, k, v, g, bias, mask, window_index=window_index
                )
            else:
                att_out = layer.attention.attention._attend(
                    q, k, v, g, bias, None if pre_masked else mask
                )
            a = a + mod.attn_gate * att_out
            xt = layer.transition.adaln.apply(a, mod.trans_scale, mod.trans_shift)
            parts = jnp.split(l_ab(xt), ab_splits, axis=-1)
            b = jax.nn.silu(parts[0]) * parts[1]
            if len(parts) == 3:
                b = b * parts[2]
            a = a + mod.trans_gate * layer.transition.linear_out(b)
            return layer.post_norm(a)

        return scan_layers(step, a, (self.layers, qkvg, qg, kv, ab, modulations, biases))
