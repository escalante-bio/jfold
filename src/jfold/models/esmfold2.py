"""ESMFold2's model-specific pieces: the sliding-window atom transformer with 3D RoPE, the
ESMC language model, the confidence head's row pooling and the Parcae recurrence around the
pair trunk. The trunk only updates the pair, so its state keeps `s_inputs` as the single."""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox.nn import Identity
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from jfold.blocks.atoms import Atoms, mean_atoms_to_tokens
from jfold.blocks.confidence import (
    AtomHead,
    DistanceEmbedding,
    PairHead,
    pairwise_distances,
)
from jfold.blocks.denoiser import DiffusionConditioning, edm_in, edm_out
from jfold.blocks.diffusion import DiffusionTransformer, PreparedLayer
from jfold.blocks.inputs import probabilities, relative_position_features
from jfold.blocks.msa import MSAModule, outer_product_sum
from jfold.blocks.pairformer import FLASH_ALIGN, PairformerStack
from jfold.blocks.windows import CenteredWindows
from jfold.model import Recycle
from jfold.models.common import arrays, atom_positions
from jfold.nn import (
    Dropout,
    LayerNorm,
    Linear,
    SinglesToPair,
    SwiGLU,
    Transition,
    fuse_linears,
    keep_dtypes,
    scan_layers,
    split_fused,
    split_key,
    to_float32,
)
from jfold.slots import (
    AbstractConfidenceModule,
    AbstractDiffusionModule,
    AbstractInputEmbedder,
    AbstractTrunk,
    AbstractTrunkInit,
    ConfidenceLogits,
    Features,
    TrunkInputs,
    TrunkState,
)

_RMS_EPS = float(jnp.finfo(jnp.float32).eps)  # torch's rms_norm default for float32
NUM_CLASSES = 33  # ESMFold2's residue classes


def atom_features(
    ref_pos: Float[Array, "N 3"],
    ref_charge: Float[Array, " N"],
    mask: Bool[Array, " N"],
    ref_element: Int[Array, " N"],
    ref_atom_name_chars: Int[Array, "N 4"],
) -> Float[Array, "N 389"]:
    """Build the atom feature vector that ESMFold2's encoders embed, with one-hots zeroed
    for padding."""
    real = mask[:, None].astype(jnp.float32)
    return jnp.concatenate(
        [
            ref_pos,
            ref_charge[:, None],
            real,
            jax.nn.one_hot(ref_element, 128) * real,
            jax.nn.one_hot(ref_atom_name_chars, 64).reshape(ref_pos.shape[0], -1) * real,
        ],
        axis=-1,
    )


def _rms_norm(x: Float[Array, "... d"]) -> Float[Array, "... d"]:
    return x * jax.lax.rsqrt(jnp.mean(x**2, axis=-1, keepdims=True) + _RMS_EPS)


def _rotate(x: Float[Array, "N H D"], cos: Float[Array, "N R"], sin: Float[Array, "N R"]):
    rot = 2 * cos.shape[-1]
    cos, sin = jnp.tile(cos, 2)[:, None], jnp.tile(sin, 2)[:, None]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    x1, x2 = jnp.split(x_rot, 2, axis=-1)
    rotated = jnp.concatenate([-x2, x1], axis=-1)
    return jnp.concatenate([x_rot * cos + rotated * sin, x_pass], axis=-1)


class Rope3D(eqx.Module):
    """Rotary angles from each atom's reference position and conformer id, rounded to
    bfloat16 as in training."""

    head_dim: int = eqx.field(static=True)
    spatial_pairs: int = eqx.field(static=True)  # per axis
    uid_pairs: int = eqx.field(static=True)
    spatial_base: float = eqx.field(static=True)
    uid_base: float = eqx.field(static=True)

    def __call__(
        self, ref_pos: Float[Array, "N 3"], ref_space_uid: Int[Array, " N"]
    ) -> tuple[Float[Array, "N R"], Float[Array, "N R"]]:
        n = self.spatial_pairs
        spatial = 1.0 / self.spatial_base ** (jnp.arange(n, dtype=jnp.float32) / n)
        uid = 1.0 / self.uid_base ** (
            jnp.arange(self.uid_pairs, dtype=jnp.float32) / self.uid_pairs
        )
        angles = jnp.concatenate(
            [
                (ref_pos[:, :, None] * spatial).reshape(ref_pos.shape[0], 3 * n),
                ref_space_uid.astype(jnp.float32)[:, None] * uid,
            ],
            axis=-1,
        )
        half = self.head_dim // 2
        if angles.shape[-1] > half:
            raise ValueError("more rotary pairs than half a head")
        angles = jnp.pad(angles, [(0, 0), (0, half - angles.shape[-1])])
        bf16 = lambda x: x.astype(jnp.bfloat16).astype(jnp.float32)
        return bf16(jnp.cos(angles)), bf16(jnp.sin(angles))


class SlidingWindowIndex(eqx.Module):
    """Precomputed atom permutation and sliding-window indices for a fixed atom mask."""

    order: Int[Array, " N"]
    inv_order: Int[Array, " N"]
    index: Int[Array, "NW K"]
    allowed: Bool[Array, "NW Q K"]


class SlidingWindowAttention(eqx.Module):
    """Gated self-attention from each atom to the real atoms within `half_window` places of
    it."""

    linear_q: Linear
    linear_k: Linear
    linear_v: Linear
    linear_g: Linear
    linear_o: Linear
    num_heads: int = eqx.field(static=True)
    half_window: int = eqx.field(static=True)
    block: int = eqx.field(static=True, default=32)  # queries per block
    flash: bool = eqx.field(static=True, default=False)
    fused_qkvg: Linear | None = None

    def _precompute_inference(self, mosaic_gpu: bool) -> "SlidingWindowAttention":
        qkvg = (
            fuse_linears(self.linear_q, self.linear_k, self.linear_v, self.linear_g)
            if mosaic_gpu
            else None
        )
        return dataclasses.replace(self, fused_qkvg=qkvg)

    def window_index(self, mask: Bool[Array, " N"]) -> SlidingWindowIndex:
        """Precompute the real-first atom permutation and sliding-window indices for `mask`."""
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
        window_index: SlidingWindowIndex | None = None,
    ) -> Float[Array, "N d"]:
        heads = lambda y: y.reshape(*y.shape[:-1], self.num_heads, -1)
        cos, sin = rope
        if self.fused_qkvg is not None:
            q_raw, k_raw, v_raw, g_raw = split_fused(
                self.fused_qkvg(x), self.linear_q, self.linear_k, self.linear_v, self.linear_g
            )
        else:
            q_raw, k_raw, v_raw, g_raw = (
                self.linear_q(x),
                self.linear_k(x),
                self.linear_v(x),
                self.linear_g(x),
            )
        q = _rotate(_rms_norm(heads(q_raw)), cos, sin)
        k = _rotate(_rms_norm(heads(k_raw)), cos, sin)
        v = heads(v_raw)
        if self.flash and self.linear_q.compute_dtype == "bfloat16":
            q, k, v = q.astype(jnp.bfloat16), k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)
        w = self.window_index(mask) if window_index is None else window_index
        # Sort real atoms first, keeping their order, so that windows count only real atoms.
        q, k, v = q[w.order], k[w.order], v[w.order]
        windows = CenteredWindows(queries=self.block, keys=self.block + 2 * self.half_window)
        out = jax.vmap(lambda q, k, v, a: jax.nn.dot_product_attention(q, k, v, mask=a[None]))(
            windows.query_blocks(q), k[w.index], v[w.index], w.allowed
        )
        out = out.reshape(-1, x.shape[-1])[: x.shape[0]][w.inv_order].astype(x.dtype)
        return self.linear_o(out * jax.nn.sigmoid(g_raw))


class SlidingWindowLayer(eqx.Module):
    """An adaLN-Zero block around sliding-window attention and a SwiGLU."""

    modulation: Linear  # silu(c) -> 6 Ca: shift, scale, gate for attention, then the FFN
    attention: SlidingWindowAttention
    ffn: SwiGLU

    def __call__(
        self,
        x: Float[Array, "N Ca"],
        modulation: Float[Array, "N 6Ca"],
        rope: tuple[Float[Array, "N R"], Float[Array, "N R"]],
        mask: Bool[Array, " N"],
        *,
        window_index: SlidingWindowIndex | None = None,
    ) -> Float[Array, "N Ca"]:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = jnp.split(modulation, 6, axis=-1)
        x = x + gate_a * self.attention(
            _rms_norm(x) * (1 + scale_a) + shift_a, rope, mask, window_index=window_index
        )
        return x + gate_f * self.ffn(_rms_norm(x) * (1 + scale_f) + shift_f)


class SlidingWindowTransformer(eqx.Module):
    """Stacked `SlidingWindowLayer`s, whose modulations, window indices and rotary angles a
    sampler computes once."""

    layers: SlidingWindowLayer  # stacked
    rope: Rope3D
    mosaic_gpu: bool = eqx.field(static=True, default=False)

    def modulations(self, c: Float[Array, "N Ca"]) -> Float[Array, "layers N 6Ca"]:
        return jax.vmap(lambda layer: layer.modulation(jax.nn.silu(c)))(self.layers)

    def window_index(self, mask: Bool[Array, " N"]) -> SlidingWindowIndex:
        return self.layers.attention.window_index(mask)

    def prepare_layers(
        self, modulations: Float[Array, "layers N 6Ca"]
    ) -> tuple[tuple[SlidingWindowLayer, Float[Array, "N 6Ca"]], ...]:
        """Unstack per-layer weights and constant modulations once outside the sampling loop."""
        num_layers = modulations.shape[0]
        at_i = lambda tree, i: jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)
        return tuple((at_i(self.layers, i), modulations[i]) for i in range(num_layers))

    def __call__(
        self,
        x: Float[Array, "N Ca"],
        modulations: Float[Array, "layers N 6Ca"],
        rope: tuple[Float[Array, "N R"], Float[Array, "N R"]],
        mask: Bool[Array, " N"],
        *,
        window_index: SlidingWindowIndex | None = None,
        prepared_layers: tuple[tuple[SlidingWindowLayer, Float[Array, "N 6Ca"]], ...] | None = None,
    ) -> Float[Array, "N Ca"]:
        if window_index is None:
            window_index = self.window_index(mask)
        if prepared_layers is not None:

            @jax.checkpoint
            def unrolled_step(x, layer, modulation):
                return keep_dtypes(layer(x, modulation, rope, mask, window_index=window_index), x)

            for layer, modulation in prepared_layers:
                x = unrolled_step(x, layer, modulation)
            return x

        def step(layer_and_modulation, x, key):
            layer, modulation = layer_and_modulation
            return layer(x, modulation, rope, mask, window_index=window_index)

        return scan_layers(
            step, x, (self.layers, modulations), unroll=True if self.mosaic_gpu else 1
        )


class AtomContext(eqx.Module):
    """The atom transformer's inputs that do not depend on the noisy positions."""

    single: Float[Array, "N Ca"]
    rope: tuple[Float[Array, "N R"], Float[Array, "N R"]]
    modulations: Float[Array, "layers N 6Ca"]
    window_index: SlidingWindowIndex
    prepared_layers: tuple[tuple[SlidingWindowLayer, Float[Array, "N 6Ca"]], ...] | None = None


class AtomEncoder(eqx.Module):
    """Encode atoms and average them per token, adding the noisy positions to the queries if
    `linear_r` is set."""

    embed_features: Linear  # atom feature vector -> Ca
    norm: LayerNorm
    linear_r: Linear | None  # scaled noisy positions -> Ca
    transformer: SlidingWindowTransformer
    linear_token: Linear  # Ca -> token width

    def condition(self, atoms: Atoms) -> AtomContext:
        c = self.norm(self.embed_features(atoms.features))
        mods = self.transformer.modulations(c)
        prepared = self.transformer.prepare_layers(mods) if self.transformer.mosaic_gpu else None
        return AtomContext(
            single=c,
            rope=self.transformer.rope(atoms.ref_pos, atoms.ref_space_uid),
            modulations=mods,
            window_index=self.transformer.window_index(atoms.mask),
            prepared_layers=prepared,
        )

    def __call__(
        self,
        context: AtomContext,
        atom_to_token: Int[Array, " N"],
        mask: Bool[Array, " N"],
        num_tokens: int,
        r: Float[Array, "N 3"] | None = None,
    ) -> tuple[Float[Array, "T Ct"], Float[Array, "N Ca"]]:
        """Return per-token aggregates and atom queries for the decoder's skip connection.
        """
        q = context.single
        if self.linear_r is not None:
            q = q + self.linear_r(r)
        q = self.transformer(
            q,
            context.modulations,
            context.rope,
            mask,
            window_index=context.window_index,
            prepared_layers=context.prepared_layers,
        )
        a = jax.nn.relu(self.linear_token(q))
        return mean_atoms_to_tokens(a, atom_to_token, mask, num_tokens), q


class AtomDecoder(eqx.Module):
    """Decode token updates to a position update per atom."""

    linear_a: Linear  # token width -> Ca
    transformer: SlidingWindowTransformer
    norm_out: LayerNorm
    linear_out: Linear  # Ca -> 3

    def __call__(
        self,
        a: Float[Array, "T Ct"],
        q: Float[Array, "N Ca"],
        context: AtomContext,
        atom_to_token: Int[Array, " N"],
        mask: Bool[Array, " N"],
    ) -> Float[Array, "N 3"]:
        q = q + self.linear_a(a)[atom_to_token]
        q = self.transformer(
            q,
            context.modulations,
            context.rope,
            mask,
            window_index=context.window_index,
            prepared_layers=context.prepared_layers,
        )
        return self.linear_out(self.norm_out(q))


class InputEmbedder(AbstractInputEmbedder[Features]):
    """Compute `s_inputs`, zeroing the MSA profile and deletion mean if `msa_profile` is
    false."""

    encoder: AtomEncoder  # without noisy positions
    msa_profile: bool = eqx.field(static=True, default=True)

    def __call__(self, features: Features) -> Float[Array, "T Ci"]:
        atoms, token_features = features.atoms, features.token_features
        if not self.msa_profile:  # residue type, then profile and deletion mean
            token_features = token_features.at[:, NUM_CLASSES:].set(0.0)
        context = self.encoder.condition(atoms)
        a, _ = self.encoder(context, atoms.atom_to_token, atoms.mask, token_features.shape[0])
        return jnp.concatenate([a, token_features], axis=-1)


def token_features(
    res_type: Float[Array, "T 33"],
    profile: Float[Array, "T 33"],
    deletion_mean: Float[Array, " T"],
    mask: Bool[Array, " T"],
) -> Float[Array, "T 67"]:
    """Build the token features, with the residue type zeroed for padding."""
    res_type = res_type * mask[:, None]
    return jnp.concatenate([res_type, profile, deletion_mean[:, None]], axis=-1)


class DiffusionContext(eqx.Module):
    """Everything a denoising step needs that depends only on the trunk."""

    s_base: Float[Array, "T Cs"]
    token_mask: Bool[Array, " T"]
    atoms: Atoms
    encoder: AtomContext
    decoder: AtomContext
    token_biases: Float[Array, "L heads T T"]
    token_biases_masked: bool = eqx.field(static=True, default=False)
    token_biases_log2e: bool = eqx.field(static=True, default=False)
    token_layers: tuple[PreparedLayer, ...] | None = None

    @property
    def atom_mask(self) -> Bool[Array, " N"]:
        """The atoms the denoiser moves, which a sampler centres and aligns on."""
        return self.atoms.mask


class DiffusionModule(AbstractDiffusionModule[Features]):
    """AF3 Algorithm 20 with ESMFold2's atom encoder and decoder, conditioned on `s_inputs`
    without the trunk single."""

    conditioning: DiffusionConditioning
    encoder: AtomEncoder
    norm_s: LayerNorm
    linear_s: Linear
    transformer: DiffusionTransformer
    norm_a: LayerNorm
    decoder: AtomDecoder

    @property
    def sigma_data(self) -> float:
        return self.conditioning.sigma_data

    def prepare(self, features: Features, inputs: TrunkInputs, state: TrunkState) -> DiffusionContext:
        z = self.conditioning.pair(state.z, inputs.extras.relative_positions)
        encoder = self.encoder.condition(features.atoms)
        dec_mods = self.decoder.transformer.modulations(encoder.single)
        dec_prepared = (
            self.decoder.transformer.prepare_layers(dec_mods)
            if self.decoder.transformer.mosaic_gpu
            else None
        )
        decoder = AtomContext(
            single=encoder.single,
            rope=encoder.rope,
            modulations=dec_mods,
            window_index=self.decoder.transformer.window_index(features.atoms.mask),
            prepared_layers=dec_prepared,
        )
        token_biases = self.transformer.pair_biases(z)
        token_biases_masked = bool(self.transformer.layers.attention.attention.flash)
        token_biases_log2e = False
        if token_biases_masked:
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            token_biases = jnp.where(
                features.token_mask[None, None, None, :],
                token_biases.astype(jnp.bfloat16),
                min_bias,
            )
            tok_att = self.transformer.layers.attention
            tok_attn = tok_att.attention
            if (
                self.transformer.mosaic_gpu
                and tok_att.keys is None
                and tok_attn.linear_g is not None
                and tok_attn.linear_q.compute_dtype == "bfloat16"
            ):
                from jfold.mosaic_gpu import is_supported, qkvg_seq_align

                tok_len = features.token_mask.shape[0]
                tok_head_dim = tok_attn.linear_q.weight.shape[-2] // tok_attn.num_heads
                if is_supported() and tok_len >= 64 and tok_head_dim in (32, 48, 64, 128):
                    log2e = math.log2(math.e)
                    token_biases = (
                        jnp.maximum(token_biases.astype(jnp.float32), -1e9) * log2e
                    ).astype(jnp.bfloat16)
                    pad_m = qkvg_seq_align(tok_len, tok_head_dim) - tok_len
                    if pad_m:
                        token_biases = jnp.pad(
                            token_biases, [(0, 0), (0, 0), (0, pad_m), (0, 0)]
                        )
                        token_biases = jnp.pad(
                            token_biases,
                            [(0, 0), (0, 0), (0, 0), (0, pad_m)],
                            constant_values=jnp.bfloat16(-1e9),
                        )
                    token_biases_log2e = True
        token_layers = (
            self.transformer.prepare_layers(token_biases) if token_biases_log2e else None
        )
        no_trunk = jnp.zeros((inputs.s_inputs.shape[0], 0), inputs.s_inputs.dtype)
        return DiffusionContext(
            s_base=self.conditioning.single_base(no_trunk, inputs.s_inputs),
            token_mask=features.token_mask,
            atoms=features.atoms,
            encoder=encoder,
            decoder=decoder,
            token_biases=token_biases,
            token_biases_masked=token_biases_masked,
            token_biases_log2e=token_biases_log2e,
            token_layers=token_layers,
        )

    def step_conditioning(
        self, context: DiffusionContext, t_hats: Float[Array, " S"]
    ) -> tuple[Float[Array, "S T Cs"], Float[Array, "S T Ct"]]:
        def one(t):
            s = self.conditioning.single_step(context.s_base, t)
            return s, self.linear_s(self.norm_s(s))

        return jax.vmap(one)(t_hats)

    def __call__(
        self,
        context: DiffusionContext,
        x_noisy: Float[Array, "N 3"],
        t: Float[Array, ""],
        step_cond: tuple[Float[Array, "T Cs"], Float[Array, "T Ct"]] | None = None,
    ) -> Float[Array, "N 3"]:
        atoms, sigma_data = context.atoms, self.sigma_data
        if step_cond is None:
            s = self.conditioning.single_step(context.s_base, t)
            s_proj = self.linear_s(self.norm_s(s))
        else:
            s, s_proj = step_cond
        r = edm_in(x_noisy, t, sigma_data)
        num_tokens = context.token_mask.shape[0]
        a, q = self.encoder(context.encoder, atoms.atom_to_token, atoms.mask, num_tokens, r)
        a = a + s_proj
        a = self.transformer(
            a,
            s,
            context.token_biases,
            context.token_mask,
            pre_masked=context.token_biases_masked,
            bias_is_log2e=context.token_biases_log2e,
            prepared_layers=context.token_layers,
        )
        r_update = self.decoder(
            self.norm_a(a), q, context.decoder, atoms.atom_to_token, atoms.mask
        )
        return edm_out(x_noisy, r_update, t, sigma_data)

    def _autocast(self, cast, *, diffusion: bool = False):
        if not diffusion:
            return self
        out = cast(self)
        keep = lambda d: (d.encoder.linear_r, d.decoder.linear_out)
        return eqx.tree_at(keep, out, keep(self), is_leaf=lambda x: x is None)


class ClampedOuterProductMean(eqx.Module):
    """The outer product mean, with the projection's bias also divided by the real row count
    (at least one)."""

    norm: LayerNorm
    linear_a: Linear
    linear_b: Linear
    linear_out: Linear
    fused_ab: Linear | None = None

    def _precompute_inference(self, mosaic_gpu: bool) -> "ClampedOuterProductMean":
        return dataclasses.replace(
            self,
            fused_ab=fuse_linears(self.linear_a, self.linear_b) if mosaic_gpu else None,
        )

    def __call__(
        self, m: Float[Array, "S T Cm"], msa_mask: Bool[Array, "S T"]
    ) -> Float[Array, "T T Cz"]:
        outer, count = outer_product_sum(
            self.norm, self.linear_a, self.linear_b, m, msa_mask, fused_ab=self.fused_ab
        )
        return self.linear_out(outer) / jnp.maximum(count, 1)[..., None]


def msa_features(
    msa: Float[Array, "S T 33"],
    has_deletion: Float[Array, "S T"],
    deletion_value: Float[Array, "S T"],
    msa_mask: Bool[Array, "S T"],
) -> Float[Array, "S T 35"]:
    """Build the MSA feature vector, with residues zeroed where masked."""
    residue = msa * msa_mask[..., None]
    return jnp.concatenate([residue, has_deletion[..., None], deletion_value[..., None]], -1)


class RowAttentionPooling(eqx.Module):
    """Pool the pair into a single by attention over each row's real columns."""

    linear_score: Linear  # Cz -> 1
    linear_out: Linear  # Cz -> Cs

    def __call__(self, z: Float[Array, "T T Cz"], mask: Bool[Array, " T"]) -> Float[Array, "T Cs"]:
        scores = jnp.where(mask[None, :], self.linear_score(z)[..., 0], -1e9)
        return self.linear_out(jnp.einsum("ij,ijc->ic", jax.nn.softmax(scores, axis=-1), z))


class ConfidenceModule(AbstractConfidenceModule[Features]):
    """ESMFold2's confidence head, which pools a single from the refined pair for the
    per-atom heads. The experimental model has no PDE or resolved heads."""

    norm_s_inputs: LayerNorm
    norm_z: LayerNorm
    singles_to_pair: SinglesToPair
    distances: DistanceEmbedding
    stack: PairformerStack  # pair-only
    pooling: RowAttentionPooling
    pae: PairHead
    plddt: AtomHead
    pde: PairHead | None = None
    resolved: AtomHead | None = None

    def __call__(
        self,
        features: Features,
        inputs: TrunkInputs,
        state: TrunkState,
        coords: Float[Array, "N 3"],
        *,
        key: PRNGKeyArray | None = None,
    ) -> ConfidenceLogits:
        extras, mask = inputs.extras, features.token_mask
        z = self.norm_z(state.z) + extras.relative_positions + extras.bonds
        z = z + self.singles_to_pair(self.norm_s_inputs(inputs.s_inputs))
        z = z + self.distances(pairwise_distances(coords[features.rep_atom]))
        stack_dtype = self.stack.layers.transition_z.linear_a.compute_dtype
        if stack_dtype is not None:
            z_in = z.astype(jnp.dtype(stack_dtype))
            _, out = self.stack(None, z_in, mask, key=key)
            z = (z_in + out).astype(jnp.float32)
        else:
            _, out = self.stack(None, z, mask, key=key)
            z = z + out
        s = self.pooling(z, mask)
        atom_to_token = features.atoms.atom_to_token
        # Each atom's index within its token, capped at the heads' last position.
        position = jnp.minimum(features.atom_position, self.plddt.weight.shape[0] - 1)
        return ConfidenceLogits(
            pae=self.pae(z),
            pde=None if self.pde is None else self.pde(z),
            plddt=self.plddt(s, atom_to_token, position),
            resolved=None if self.resolved is None else self.resolved(s, atom_to_token, position),
        )

    def _autocast(self, cast):
        out = cast(self)
        keep = lambda m: (m.pae, m.pde, m.plddt, m.resolved)
        return eqx.tree_at(keep, out, keep(self), is_leaf=lambda x: x is None)


def _flash_attend(
    q: Float[Array, "L H D"],
    k: Float[Array, "L H D"],
    v: Float[Array, "L H D"],
    attend: Bool[Array, "L L"],
) -> Float[Array, "L H D"]:
    """Run cuDNN flash attention in bfloat16, padding the sequence axis to `FLASH_ALIGN`."""
    num = q.shape[0]
    padding = -num % FLASH_ALIGN
    bf16 = lambda x: jnp.pad(x.astype(jnp.bfloat16), [(0, padding), (0, 0), (0, 0)])[None]
    mask = jnp.pad(attend, [(0, padding), (0, padding)])
    if padding:
        # Padded rows attend only to themselves so softmax never sees an all-False row.
        mask = mask.at[num:, num:].set(jnp.eye(padding, dtype=bool))
    out = jax.nn.dot_product_attention(
        bf16(q), bf16(k), bf16(v), mask=mask[None, None], implementation="cudnn"
    )
    return out[0, :num]


class ESMCLayer(eqx.Module):
    """A pre-norm ESMC transformer block with rotary positions and scaled-down residuals."""

    norm: LayerNorm
    linear_q: Linear
    linear_k: Linear
    linear_v: Linear
    norm_q: LayerNorm
    norm_k: LayerNorm
    linear_o: Linear
    transition: Transition
    num_heads: int = eqx.field(static=True)
    residual_scale: float = eqx.field(static=True)

    def __call__(
        self,
        x: Float[Array, "L D"],
        rope: tuple[Float[Array, "L R"], Float[Array, "L R"]],
        attend: Bool[Array, "L L"],
        *,
        flash: bool = False,
    ) -> Float[Array, "L D"]:
        heads = lambda y: y.reshape(*y.shape[:-1], self.num_heads, -1)
        h = self.norm(x)
        q = _rotate(heads(self.norm_q(self.linear_q(h))), *rope)
        k = _rotate(heads(self.norm_k(self.linear_k(h))), *rope)
        v = heads(self.linear_v(h))
        if flash:
            o = _flash_attend(q, k, v, attend)
        else:
            q, k, v = to_float32((q, k, v))
            o = jax.nn.dot_product_attention(q, k, v, mask=attend[None])
        x = x + self.linear_o(o.reshape(x.shape)) / self.residual_scale
        return x + self.transition(x) / self.residual_scale


class ESMC(eqx.Module):
    """The ESMC language model, returning every layer's input and the final normalised
    output."""

    embed: Linear  # token probability vectors -> D
    layers: ESMCLayer  # stacked
    norm: LayerNorm
    rope_base: float = eqx.field(static=True, default=10000.0)
    flash: bool = eqx.field(static=True, default=False)

    def __call__(
        self,
        tokens: Float[Array, "L V"],
        sequence_id: Int[Array, " L"],
        mask: Bool[Array, " L"],
        *,
        key: PRNGKeyArray | None = None,
    ) -> Float[Array, "layers+1 L D"]:
        """Run ESMC, with positions attending only within their `sequence_id`."""
        x = self.embed(tokens)
        head_dim = x.shape[-1] // self.layers.num_heads
        inv_freq = 1.0 / self.rope_base ** (
            jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim
        )
        angles = jnp.arange(tokens.shape[0], dtype=jnp.float32)[:, None] * inv_freq
        rope = (jnp.cos(angles), jnp.sin(angles))
        attend = (sequence_id[:, None] == sequence_id[None, :]) & mask[None, :]

        @jax.checkpoint
        def body(x, layer):
            return keep_dtypes(layer(x, rope, attend, flash=self.flash), x), x

        x, hidden = jax.lax.scan(body, x, self.layers)
        return jnp.concatenate([hidden, self.norm(x)[None]])


# ESMC's token ids, from `esm`'s `EsmSequenceTokenizer`.
ESMC_VOCAB: dict[str, int] = {
    token: i
    for i, token in enumerate(
        ["<cls>", "<pad>", "<eos>", "<unk>", *"LAGVSERTIDPKQNFYMHWCXBUZO.-|", "<mask>"]
    )
}


class MaskedLMHead(eqx.Module):
    """ESMC's masked-language-model head (`EsmcForMaskedLM.lm_head`)."""

    dense: Linear
    norm: LayerNorm
    output: Linear  # D -> vocabulary

    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... V"]:
        return self.output(self.norm(jax.nn.gelu(self.dense(x), approximate=False)))


class ESMCForMaskedLM(eqx.Module):
    """ESMC with its masked-language-model head, taking probability vectors so a soft
    sequence gets gradients."""

    head: MaskedLMHead
    # `jfold.pretrained` attaches the shared ESMC when loading.
    esmc: ESMC | None = None

    def __call__(
        self,
        tokens: Float[Array, "L V"],
        sequence_id: Int[Array, " L"] | None = None,
        mask: Bool[Array, " L"] | None = None,
        *,
        key: PRNGKeyArray | None = None,
    ) -> Float[Array, "L V"]:
        """Return logits, treating all positions as one chain and attending to all by
        default."""
        if self.esmc is None:
            raise ValueError("this model has no ESMC: load it with `jfold.pretrained`")
        length = tokens.shape[0]
        sequence_id = jnp.zeros(length, int) if sequence_id is None else sequence_id
        mask = jnp.ones(length, bool) if mask is None else mask
        return self.head(self.esmc(tokens, sequence_id, mask, key=key)[-1])


class LanguageModelPair(eqx.Module):
    """Build a pair from a softmax-weighted mix of the language model's layer states."""

    norm_hidden: LayerNorm
    linear_hidden: Linear  # D -> Cz
    layer_logits: Float[Array, " layers"]
    linear_down: Linear
    mlp_in: Linear  # [x_i * x_j, x_i - x_j] -> Cz
    mlp_out: Linear
    norm_out: LayerNorm

    def __call__(self, hidden: Float[Array, "layers T D"]) -> Float[Array, "T T Cz"]:
        x = jnp.einsum(
            "l,ltd->td",
            jax.nn.softmax(self.layer_logits),
            self.norm_hidden(hidden),
        )
        x = self.linear_down(self.linear_hidden(x))
        pair = jnp.concatenate([x[:, None] * x[None, :], x[:, None] - x[None, :]], axis=-1)
        pair = self.mlp_out(jax.nn.gelu(self.mlp_in(pair), approximate=False))
        return self.norm_out(pair)


class Parcae(eqx.Module):
    """The pair trunk's linear recurrence, which decays the state and adds `B norm(input)`
    each loop."""

    norm: LayerNorm
    log_a: Float[Array, " Cz"]
    log_delta: Float[Array, " Cz"]
    b: Float[Array, "Cz Cz"]
    readout: Linear

    def __call__(
        self, z: Float[Array, "T T Cz"], injected: Float[Array, "T T Cz"]
    ) -> Float[Array, "T T Cz"]:
        delta = jax.nn.softplus(self.log_delta)
        a = jnp.exp(-delta * jnp.exp(self.log_a))
        return a * z + self.norm(injected) @ (delta[:, None] * self.b).T


class LanguageModelInput(eqx.Module):
    """ESMFold2's language-model input: either precomputed ESMC states or ESMC's input for
    the trunk init to run."""

    hidden: Float[Array, "layers T D"] | None = None
    tokens: Float[Array, "L V"] | None = None
    sequence_id: Int[Array, " L"] | None = None
    positions: Int[Array, " T"] | None = None


class TrunkExtras(eqx.Module):
    """What the trunk, diffusion and confidence modules read beyond `TrunkInputs`."""

    relative_positions: Float[Array, "T T Cz"]  # embedded
    bonds: Float[Array, "T T Cz"]  # embedded
    lm_pair: Float[Array, "T T Cz"]
    msa_features: Float[Array, "S T 35"] | None  # with masked columns, as every loop reads them
    msa_mask: Bool[Array, "S T"] | None


def mask_msa_columns(
    msa_mask: Bool[Array, "S T"], rate: float, key: PRNGKeyArray
) -> Bool[Array, "S T"]:
    """Mask a random fraction `rate` of token columns in every MSA row except the query."""
    keep = jax.random.uniform(key, msa_mask.shape[1:]) >= rate
    return msa_mask & (keep[None, :] | (jnp.arange(msa_mask.shape[0]) == 0)[:, None])


def language_model_hidden(esmc: ESMC | None, features: Features) -> Float[Array, "layers T D"]:
    """Return the features' precomputed ESMC states, or else run ESMC on their sequence."""
    lm = features.extras
    if lm.hidden is not None:
        return lm.hidden
    if esmc is None:
        raise ValueError(
            "ESMFold2 needs its language model: this model has no ESMC (load it with "
            "`jfold.pretrained.load`, which attaches it) and the features carry no "
            "`lm_hidden_states`"
        )
    mask = jnp.ones(lm.sequence_id.shape, bool)
    hidden = esmc(lm.tokens, lm.sequence_id, mask)
    return jnp.swapaxes(token_hidden_states(hidden, lm.positions), 0, 1)


class TrunkInit(AbstractTrunkInit[Features]):
    """Build the initial pair, the language model's pair and the column-masked MSA. With
    `lm_dropout`, as in the experimental type, the language model's pair is added here
    instead of on every loop."""

    singles_to_pair: SinglesToPair  # s_inputs -> pair
    relative_positions: Linear
    bonds: Linear
    language_model: LanguageModelPair
    # `jfold.pretrained` attaches the shared ESMC when loading.
    esmc: ESMC | None = None
    lm_dropout: Dropout | Identity | None = None
    # The fraction of MSA columns masked outside the query, drawn once per forward pass.
    msa_column_mask_rate: float = eqx.field(static=True, default=0.0)

    def __call__(
        self, features: Features, s_inputs: Float[Array, "T Ci"], *, key: PRNGKeyArray | None = None
    ) -> TrunkInputs:
        k_columns, k_dropout = split_key(key)
        relative_positions = self.relative_positions(features.relative_positions)
        bonds = self.bonds(features.bonds)
        lm_pair = self.language_model(language_model_hidden(self.esmc, features))
        msa, msa_mask = features.msa_features, features.msa_mask
        if msa is not None and self.msa_column_mask_rate > 0:
            if k_columns is None:
                raise ValueError("ESMFold2 masks MSA columns at random: pass a key")
            msa_mask = mask_msa_columns(msa_mask, self.msa_column_mask_rate, k_columns)
            residue = msa[..., :-2] * msa_mask[..., None]  # masked residues are zero
            msa = jnp.concatenate([residue, msa[..., -2:]], axis=-1)
        z_init = self.singles_to_pair(s_inputs) + relative_positions + bonds
        if self.lm_dropout is not None:
            z_init = z_init + self.lm_dropout(lm_pair, key=k_dropout)
        return TrunkInputs(
            s_inputs=s_inputs,
            s_init=s_inputs,
            z_init=z_init,
            extras=TrunkExtras(
                relative_positions=relative_positions,
                bonds=bonds,
                lm_pair=lm_pair,
                msa_features=msa,
                msa_mask=msa_mask,
            ),
        )


class ParcaeTrunk(AbstractTrunk[Features]):
    """The release type's pair trunk, a Parcae recurrence from a random state that `finish`
    reads out through the coda."""

    lm_encoder: PairformerStack | None
    msa: MSAModule | None
    parcae: Parcae
    trunk: PairformerStack
    coda: PairformerStack
    # On by default because upstream applies this dropout at inference too.
    lm_dropout: Dropout | Identity = eqx.field(default_factory=Identity)

    def init_state(self, inputs: TrunkInputs, *, key: PRNGKeyArray | None = None) -> TrunkState:
        """Draw a random pair from a normal with std `sqrt(2 / (5 Cz))`, truncated at 3 std.
        """
        if key is None:
            raise ValueError("ESMFold2's trunk starts from a random state: pass a key")
        std = math.sqrt(2.0 / (5.0 * inputs.z_init.shape[-1]))
        z = std * jax.random.truncated_normal(key, -3.0, 3.0, inputs.z_init.shape)
        return TrunkState(s=inputs.s_init, z=z)

    def __call__(
        self,
        features: Features,
        inputs: TrunkInputs,
        state: TrunkState,
        *,
        key: PRNGKeyArray | None = None,
    ) -> TrunkState:
        k_dropout, k_lm, k_msa, k_trunk = split_key(key, 4)
        mask, extras = features.token_mask, inputs.extras
        injected = inputs.z_init
        lm_pair = self.lm_dropout(extras.lm_pair, key=k_dropout)
        if self.lm_encoder is None:
            injected = injected + lm_pair
        if self.msa is not None and extras.msa_features is not None:
            # The MSA module's output pair (its input plus updates) replaces the input.
            _, injected = self.msa(
                injected, extras.msa_features, inputs.s_inputs, extras.msa_mask, mask, key=k_msa
            )
        if self.lm_encoder is not None:
            injected = injected + self.lm_encoder(None, lm_pair, mask, key=k_lm)[1]
        z = self.parcae(state.z, injected)
        return TrunkState(s=state.s, z=self.trunk(None, z, mask, key=k_trunk)[1])

    def finish(
        self, features: Features, state: TrunkState, *, key: PRNGKeyArray | None = None
    ) -> TrunkState:
        z = self.coda(None, self.parcae.readout(state.z), features.token_mask, key=key)[1]
        return TrunkState(s=state.s, z=z)


class TrackedMSA(eqx.Module):
    """The experimental model's MSA update, zero when the MSA has no rows after the query.
    """

    module: MSAModule

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        msa_features: Float[Array, "S T F"],
        s_inputs: Float[Array, "T Ci"],
        msa_mask: Bool[Array, "S T"],
        mask: Bool[Array, " T"],
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "T T Cz"]:
        _, z = self.module(z, msa_features, s_inputs, msa_mask, mask, key=key)
        return jnp.where(msa_mask[1:].any(), z, 0.0)


class RecyclingPairTrunk(AbstractTrunk[Features]):
    """The experimental type's pair trunk, which recycles the previous pair as in AF3."""

    recycle: Recycle
    msa: TrackedMSA | None
    trunk: PairformerStack

    def init_state(self, inputs: TrunkInputs, *, key: PRNGKeyArray | None = None) -> TrunkState:
        return TrunkState(s=inputs.s_init, z=jnp.zeros_like(inputs.z_init))

    def __call__(
        self,
        features: Features,
        inputs: TrunkInputs,
        state: TrunkState,
        *,
        key: PRNGKeyArray | None = None,
    ) -> TrunkState:
        k_msa, k_trunk = split_key(key)
        mask, extras = features.token_mask, inputs.extras
        z = self.recycle(inputs.z_init, state.z)
        if self.msa is not None and extras.msa_features is not None:
            z = z + self.msa(
                z, extras.msa_features, inputs.s_inputs, extras.msa_mask, mask, key=k_msa
            )
        return TrunkState(s=state.s, z=self.trunk(None, z, mask, key=k_trunk)[1])


def features(f: dict, *, r_max: int = 32, s_max: int = 2) -> Features:
    """Build `Features` from the keyword arguments of `EsmFold2Model.forward`, where
    `res_type` and `msa` may be soft. Without `lm_hidden_states`, the chain, residue and
    molecule ids must be concrete because they set the layout of ESMC's input."""
    layout = None if "lm_hidden_states" in f else _static_lm_layout(f)
    a = arrays(f)
    token_mask = a["token_attention_mask"].astype(bool)
    atom_mask = a["atom_attention_mask"].astype(bool)
    num_tokens = token_mask.shape[0]
    atom_to_token = jnp.where(atom_mask, a["atom_to_token"], 0)
    res_type = probabilities(a["res_type"], 33)
    msa = msa_mask = None
    if "msa" in a:
        msa = probabilities(a["msa"], 33)
        msa_mask = a.get("msa_attention_mask", jnp.broadcast_to(token_mask, msa.shape[:2]))
        msa_mask = msa_mask.astype(bool)
        zeros = jnp.zeros(msa.shape[:2], jnp.float32)
        msa = msa_features(
            msa,
            a.get("has_deletion", zeros).astype(jnp.float32),
            a.get("deletion_value", zeros).astype(jnp.float32),
            msa_mask,
        )
        profile = msa[..., :33].sum(0) / jnp.maximum(msa_mask.sum(0), 1)[:, None]
    else:
        profile = res_type * token_mask[:, None]
    deletion_mean = a.get("deletion_mean", jnp.zeros(num_tokens)).astype(jnp.float32)
    asym_id = a["asym_id"]
    lm_hidden = a.get("lm_hidden_states")
    ref_pos = a["ref_pos"].astype(jnp.float32)
    return Features(
        atoms=Atoms(
            features=atom_features(
                ref_pos,
                a["ref_charge"].astype(jnp.float32),
                atom_mask,
                a["ref_element"],
                a["ref_atom_name_chars"],
            ),
            ref_pos=ref_pos,
            ref_space_uid=a["ref_space_uid"],
            atom_to_token=atom_to_token,
            mask=atom_mask,
        ),
        token_features=token_features(res_type, profile, deletion_mean, token_mask),
        relative_positions=relative_position_features(
            asym_id,
            a["residue_index"],
            a["entity_id"],
            a["token_index"],
            a["sym_id"],
            r_max=r_max,
            s_max=s_max,
            chain_offset=asym_id[:, None] != asym_id[None, :],
        ),
        bonds=a["token_bonds"].astype(jnp.float32).reshape(num_tokens, num_tokens, 1),
        token_mask=token_mask,
        asym_id=asym_id,
        rep_atom=a["distogram_atom_idx"],
        atom_position=atom_positions(atom_to_token, atom_mask, num_tokens),
        msa_features=msa,
        msa_mask=msa_mask,
        extras=LanguageModelInput(
            hidden=None if lm_hidden is None else jnp.swapaxes(lm_hidden, 0, 1).astype(jnp.float32),
            tokens=None if layout is None else lm_input(layout, esmc_residues(res_type)),
            sequence_id=None if layout is None else jnp.array(layout.sequence_id),
            positions=None if layout is None else jnp.array(layout.positions),
        ),
    )


def _static_lm_layout(f: dict) -> "LMLayout":
    keys = ("asym_id", "residue_index", "mol_type", "token_attention_mask")
    missing = [k for k in keys if k not in f]
    if missing:
        raise ValueError(f"ESMC's input needs {missing} (or pass `lm_hidden_states`)")
    if any(isinstance(f[k], jax.core.Tracer) for k in keys):
        raise ValueError(
            "ESMC's input needs concrete chain, residue and molecule ids: build the features "
            "outside `jit` (only `res_type` and `msa` may be traced), or pass "
            "`lm_hidden_states`"
        )
    ids = {k: np.asarray(f[k]) for k in keys}
    protein = (ids["mol_type"] == 0) & ids["token_attention_mask"].astype(bool)
    return lm_layout(ids["asym_id"], ids["residue_index"], protein)


# ESMC's column for each of ESMFold2's 33 residue classes, with `<unk>` for non-protein.
_ESMC_COLUMN = np.array(
    [3, 3, 5, 10, 17, 13, 23, 16, 9, 6, 21, 12, 4, 15, 20, 18, 14, 8, 11, 22, 19, 7, 24] + [3] * 10
)
_BOS, _EOS = 0, 2


def esmc_residues(res_type: Float[Array, "T 33"], vocab: int = 64) -> Float[Array, "T V"]:
    """Map residue probability vectors to ESMC's amino-acid columns."""
    return res_type @ jax.nn.one_hot(_ESMC_COLUMN, vocab)


class LMLayout(eqx.Module):
    """Where a system's protein residues sit in ESMC's input, with each chain wrapped in BOS
    and EOS."""

    source: Int[Array, " L"]  # the system token in each row, -1 for BOS/EOS
    special: Int[Array, " L"]  # the BOS/EOS token id in each special row
    sequence_id: Int[Array, " L"]  # each row's chain (`ESMC`'s `sequence_id`)
    positions: Int[Array, " T"]  # each system token's row, -1 off-protein


def lm_layout(asym_id: np.ndarray, residue_index: np.ndarray, protein: np.ndarray) -> LMLayout:
    """Build an `LMLayout` from numpy chain and residue ids."""
    index = np.flatnonzero(protein)
    keys = list(zip(asym_id[index].tolist(), residue_index[index].tolist(), strict=True))
    first = {}
    for i, key in zip(index.tolist(), keys, strict=True):
        first.setdefault(key, i)
    source, special, sequence_id, position_of = [], [], [], {}
    for chain, cid in enumerate(sorted({a for a, _ in first})):
        source.append(-1)
        special.append(_BOS)
        for key, i in first.items():
            if key[0] == cid:
                position_of[key] = len(source)
                source.append(i)
                special.append(_BOS)
        source.append(-1)
        special.append(_EOS)
        sequence_id += [chain] * (len(source) - len(sequence_id))
    positions = np.full(len(asym_id), -1)
    positions[index] = [position_of[key] for key in keys]
    return LMLayout(
        source=np.array(source),
        special=np.array(special),
        sequence_id=np.array(sequence_id),
        positions=positions,
    )


def lm_input(layout: LMLayout, residues: Float[Array, "T V"]) -> Float[Array, "L V"]:
    """Build ESMC's input matrix from residue vectors and one-hot BOS and EOS rows."""
    special = jax.nn.one_hot(layout.special, residues.shape[-1])
    return jnp.where(layout.source[:, None] >= 0, residues[layout.source], special)


def token_hidden_states(
    hidden: Float[Array, "layers L D"], positions: Int[Array, " T"]
) -> Float[Array, "T layers D"]:
    """Gather ESMC's states for each system token, zero off-protein."""
    states = jnp.where(positions[None, :, None] >= 0, hidden[:, positions], 0.0)
    return jnp.swapaxes(states, 0, 1)
