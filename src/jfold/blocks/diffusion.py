"""The diffusion transformer of AF3 Algorithms 23-26, which runs over tokens or, with
`LocalAttention`, over atoms in windows."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox.nn import Identity
from jaxtyping import Array, Bool, Float, Int

from jfold.blocks.windows import CenteredWindows, LocalAttention, Windows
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


class FoldedModulations(eqx.Module):
    """Pre-folded `AdaLN.norm_s` + stacked modulation/gate projections across all layers of a
    `DiffusionTransformer`, built once at model-transform time so `modulations(s)` runs one
    standardization and two large flat GEMMs instead of 2L LayerNorms and 3L small GEMMs."""

    w_ss: Float[Array, "Oss Cs"]
    b_ss: Float[Array, " Oss"]
    w_g: Float[Array, "Og Cs"]
    b_g: Float[Array, " Og"]
    eps: float = eqx.field(static=True)
    num_layers: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    compute_dtype: str = eqx.field(static=True, default="bfloat16")

    def __call__(self, s: Float[Array, "N Cs"]) -> LayerModulations:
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
        # Layout [4, L, N, Ca] / [2, L, N, Ca] so each field is contiguous [L, N, Ca]
        # and per-layer indexing `x[i]` in unrolled diffusion is a zero-copy slice.
        o_ss = o_ss.reshape(n, 4, self.num_layers, self.out_dim).transpose(1, 2, 0, 3)
        o_g = o_g.reshape(n, 2, self.num_layers, self.out_dim).transpose(1, 2, 0, 3)
        return LayerModulations(
            attn_scale=jax.nn.sigmoid(o_ss[0]).astype(dtype),
            attn_shift=o_ss[1],
            keys_scale=None,
            keys_shift=None,
            trans_scale=jax.nn.sigmoid(o_ss[2]).astype(dtype),
            trans_shift=o_ss[3],
            attn_gate=o_g[0],
            trans_gate=o_g[1],
        )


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


class PreparedLayer(eqx.Module):
    """One unstacked, weight-fused `DiffusionTransformerLayer` with its precomputed bias and
    (for atom transformers) constant modulations, built once outside the sampling loop so
    unrolled steps do not re-slice stacked weights or biases."""

    layer: "DiffusionTransformerLayer"
    qkvg: Linear | None
    qg: Linear | None
    kv: Linear | None
    ab: Linear
    bias: Float[Array, "heads ..."]
    modulations: LayerModulations | None = None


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
    mosaic_gpu: bool = eqx.field(default=False, static=True)
    folded_modulations: FoldedModulations | None = None
    fused_qkvg: Linear | None = None
    fused_qg: Linear | None = None
    fused_kv: Linear | None = None
    fused_ab: Linear | None = None

    def with_precomputed(self) -> "DiffusionTransformer":
        """Pre-fuse per-layer attention/transition weights and fold `AdaLN.norm_s` into a
        single flat modulation projection once at model-transform time."""
        import dataclasses

        qkvg, _, qg, _, kv, _, ab, _ = self._compute_fused_projections()
        folded = None
        att, trans = self.layers.attention, self.layers.transition
        if (
            att.keys is None
            and att.adaln.linear_scale.compute_dtype == "bfloat16"
            and trans.adaln.linear_scale.compute_dtype == "bfloat16"
            and att.linear_gate.compute_dtype == "bfloat16"
            and trans.linear_gate.compute_dtype == "bfloat16"
            and att.adaln.norm_s.eps == trans.adaln.norm_s.eps
        ):
            dtype = jnp.bfloat16
            w_att, b_att = _fold_adaln_pair(
                att.adaln.norm_s, att.adaln.linear_scale, att.adaln.linear_shift, dtype
            )
            w_tr, b_tr = _fold_adaln_pair(
                trans.adaln.norm_s, trans.adaln.linear_scale, trans.adaln.linear_shift, dtype
            )
            num_layers, _, cs = w_att.shape
            out_dim = att.adaln.linear_scale.weight.shape[-2]
            # Order as [4, L, Ca, Cs] and [2, L, Ca, Cs] so each modulation field is contiguous.
            w_ss = jnp.stack(
                [
                    w_att[:, :out_dim],
                    w_att[:, out_dim:],
                    w_tr[:, :out_dim],
                    w_tr[:, out_dim:],
                ],
                axis=0,
            )
            b_ss = jnp.stack(
                [
                    b_att[:, :out_dim],
                    b_att[:, out_dim:],
                    b_tr[:, :out_dim],
                    b_tr[:, out_dim:],
                ],
                axis=0,
            )
            w_g = jnp.stack(
                [att.linear_gate.weight.astype(dtype), trans.linear_gate.weight.astype(dtype)],
                axis=0,
            )
            b_ag = (
                jnp.zeros((num_layers, out_dim), dtype)
                if att.linear_gate.bias is None
                else att.linear_gate.bias.astype(dtype)
            )
            b_tg = (
                jnp.zeros((num_layers, out_dim), dtype)
                if trans.linear_gate.bias is None
                else trans.linear_gate.bias.astype(dtype)
            )
            b_g = jnp.stack([b_ag, b_tg], axis=0)
            folded = FoldedModulations(
                w_ss=w_ss.reshape(-1, cs),
                b_ss=b_ss.reshape(-1),
                w_g=w_g.reshape(-1, cs),
                b_g=b_g.reshape(-1),
                eps=att.adaln.norm_s.eps,
                num_layers=num_layers,
                out_dim=out_dim,
                compute_dtype="bfloat16",
            )
        return dataclasses.replace(
            self,
            folded_modulations=folded,
            fused_qkvg=qkvg,
            fused_qg=qg,
            fused_kv=kv,
            fused_ab=ab,
        )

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
        if self.folded_modulations is not None:
            return self.folded_modulations(s)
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

    def _compute_fused_projections(self):
        att_m, trans_m = self.layers.attention, self.layers.transition
        is_local = isinstance(att_m.attention, LocalAttention)
        attn = att_m.attention.attention if is_local else att_m.attention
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
        ab_splits = tuple(
            np.cumsum([l.weight.shape[-2] for l in trans_linears[:-1]]).tolist()
        )
        return qkvg, qkv_splits, qg, qg_splits, kv, kv_splits, ab, ab_splits

    def _fused_projections(self):
        if self.fused_ab is not None and (self.fused_qkvg is not None or self.fused_qg is not None):
            att_m, trans_m = self.layers.attention, self.layers.transition
            is_local = isinstance(att_m.attention, LocalAttention)
            attn = att_m.attention.attention if is_local else att_m.attention
            if att_m.keys is None:
                qkv_splits = tuple(
                    np.cumsum(
                        [l.weight.shape[-2] for l in (attn.linear_q, attn.linear_k, attn.linear_v)]
                    ).tolist()
                )
                qg_splits = kv_splits = ()
            else:
                qkv_splits = ()
                qg_splits = (attn.linear_q.weight.shape[-2],)
                kv_splits = (attn.linear_k.weight.shape[-2],)
            trans_linears = (
                (trans_m.linear_a, trans_m.linear_b, trans_m.linear_c)
                if trans_m.linear_c is not None
                else (trans_m.linear_a, trans_m.linear_b)
            )
            ab_splits = tuple(
                np.cumsum([l.weight.shape[-2] for l in trans_linears[:-1]]).tolist()
            )
            return (
                self.fused_qkvg,
                qkv_splits,
                self.fused_qg,
                qg_splits,
                self.fused_kv,
                kv_splits,
                self.fused_ab,
                ab_splits,
            )
        return self._compute_fused_projections()

    def prepare_layers(
        self,
        biases: Float[Array, "layers heads ..."],
        modulations: LayerModulations | None = None,
    ) -> tuple[PreparedLayer, ...]:
        """Pre-fuse and unstack per-layer weights, biases, and optional constant modulations
        once outside the diffusion sampling loop."""
        qkvg, _, qg, _, kv, _, ab, _ = self._fused_projections()
        num_layers = biases.shape[0]
        at_i = lambda tree, i: jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)
        return tuple(
            PreparedLayer(
                layer=at_i(self.layers, i),
                qkvg=None if qkvg is None else at_i(qkvg, i),
                qg=None if qg is None else at_i(qg, i),
                kv=None if kv is None else at_i(kv, i),
                ab=at_i(ab, i),
                bias=biases[i],
                modulations=None if modulations is None else at_i(modulations, i),
            )
            for i in range(num_layers)
        )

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
        prepared_layers: tuple[PreparedLayer, ...] | None = None,
    ) -> Float[Array, "N Ca"]:
        att_m, trans_m = self.layers.attention, self.layers.transition
        is_local = isinstance(att_m.attention, LocalAttention)
        attn = att_m.attention.attention if is_local else att_m.attention
        if is_local and window_index is None:
            window_index = att_m.attention.windows.key_index(mask)

        # Check whether Hopper Mosaic GPU attention kernels apply (also enables full layer
        # unrolling so XLA captures the entire denoising step in a single CUDA Graph).
        use_mgpu_qkvg = False
        use_mgpu_local = False
        orig_len = a.shape[0]
        if (
            self.mosaic_gpu
            and attn.flash
            and attn.linear_g is not None
            and attn.linear_q.compute_dtype == "bfloat16"
        ):
            from jfold.mosaic_gpu import is_supported

            head_dim = attn.linear_q.weight.shape[-2] // attn.num_heads
            if is_supported():
                if not is_local and att_m.keys is None and orig_len >= 64 and head_dim in (32, 48, 64, 128):
                    use_mgpu_qkvg = True
                elif (
                    is_local
                    and isinstance(att_m.attention.windows, CenteredWindows)
                    and att_m.attention.windows.queries == 32
                    and att_m.attention.windows.keys == 128
                    and orig_len >= 64
                    and head_dim in (32, 64)
                ):
                    use_mgpu_local = True

        pad_len = 0
        if use_mgpu_qkvg:
            bias_len = prepared_layers[0].bias.shape[-1] if prepared_layers is not None else biases.shape[-1]
            if prepared_layers is None:
                if not pre_masked:
                    biases = jnp.where(
                        mask[None, None, None, :], biases.astype(jnp.bfloat16), jnp.bfloat16(-1e9)
                    )
                else:
                    biases = biases.astype(jnp.bfloat16)
            if bias_len > orig_len:
                pad_len = bias_len - orig_len
                a = jnp.pad(a, [(0, pad_len), (0, 0)])
                if modulations is None:
                    # Pad `s` once before computing modulations instead of padding all 6xL outputs.
                    modulations = self.modulations(jnp.pad(s, [(0, pad_len), (0, 0)]))
                else:
                    modulations = jax.tree.map(
                        lambda x: None if x is None else jnp.pad(x, [(0, 0), (0, pad_len), (0, 0)]),
                        modulations,
                    )
        elif use_mgpu_local and not pre_masked and prepared_layers is None:
            _, valid = window_index
            biases = jnp.where(
                valid[None, None, :, None, :], biases.astype(jnp.bfloat16), jnp.bfloat16(-1e9)
            )
            pre_masked = True

        if modulations is None and (prepared_layers is None or prepared_layers[0].modulations is None):
            modulations = self.modulations(s)

        qkv_splits = tuple(
            np.cumsum([l.weight.shape[-2] for l in (attn.linear_q, attn.linear_k, attn.linear_v)]).tolist()
        ) if att_m.keys is None else ()
        qg_splits = () if att_m.keys is None else (attn.linear_q.weight.shape[-2],)
        kv_splits = () if att_m.keys is None else (attn.linear_k.weight.shape[-2],)
        trans_linears = (
            (trans_m.linear_a, trans_m.linear_b, trans_m.linear_c)
            if trans_m.linear_c is not None
            else (trans_m.linear_a, trans_m.linear_b)
        )
        ab_splits = tuple(np.cumsum([l.weight.shape[-2] for l in trans_linears[:-1]]).tolist())

        def run_one(layer, l_qkvg, l_qg, l_kv, l_ab, mod, bias, a):
            x = layer.attention.adaln.apply(a, mod.attn_scale, mod.attn_shift)
            if use_mgpu_qkvg:
                from jfold.mosaic_gpu import fused_qkvg_attention

                qkvg_h = (
                    l_qkvg(x)
                    .astype(jnp.bfloat16)
                    .reshape(x.shape[0], 4, attn.num_heads, -1)
                )
                o = fused_qkvg_attention(qkvg_h, bias, bias_is_log2e=bias_is_log2e)
                att_out = layer.attention.attention.linear_o(o.reshape(x.shape[0], -1))
            else:
                if l_qkvg is not None:
                    q, k, v, g = jnp.split(l_qkvg(x), qkv_splits, axis=-1)
                else:
                    kv_src = x if isinstance(layer.attention.keys, RenormKeys) else a
                    kv_in = layer.attention.keys.adaln.apply(
                        kv_src, mod.keys_scale, mod.keys_shift
                    )
                    q, g = jnp.split(l_qg(x), qg_splits, axis=-1)
                    k, v = jnp.split(l_kv(kv_in), kv_splits, axis=-1)
                if is_local:
                    att_out = layer.attention.attention._attend(
                        q,
                        k,
                        v,
                        g,
                        bias,
                        mask,
                        window_index=window_index,
                        mosaic_gpu=use_mgpu_local,
                        pre_masked=pre_masked,
                        bias_is_log2e=bias_is_log2e,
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

        if prepared_layers is not None:
            from jfold.nn import keep_dtypes

            at_i = lambda tree, i: jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)

            @jax.checkpoint
            def unrolled_step(a, prep, mod):
                return keep_dtypes(
                    run_one(prep.layer, prep.qkvg, prep.qg, prep.kv, prep.ab, mod, prep.bias, a),
                    a,
                )

            for i, prep in enumerate(prepared_layers):
                mod = prep.modulations if prep.modulations is not None else at_i(modulations, i)
                a = unrolled_step(a, prep, mod)
            return a[:orig_len] if pad_len else a

        qkvg, _, qg, _, kv, _, ab, _ = self._fused_projections()

        def step(item, a, key):
            layer, l_qkvg, l_qg, l_kv, l_ab, mod, bias = item
            return run_one(layer, l_qkvg, l_qg, l_kv, l_ab, mod, bias, a)

        unroll = True if (use_mgpu_qkvg or use_mgpu_local) else 1
        out = scan_layers(step, a, (self.layers, qkvg, qg, kv, ab, modulations, biases), unroll=unroll)
        return out[:orig_len] if pad_len else out
