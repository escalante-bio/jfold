"""The diffusion module of AF3 Algorithms 20 and 21, which denoises atom positions given
the trunk output."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox.nn import Identity
from jaxtyping import Array, Bool, Float, Int

from jfold.blocks.atoms import AtomAttentionDecoder, AtomAttentionEncoder, Atoms
from jfold.blocks.diffusion import DiffusionTransformer, LayerModulations, PreparedLayer
from jfold.blocks.windows import CenteredWindows
from jfold.nn import LayerNorm, Linear, Transition
from jfold.slots import AbstractDiffusionModule, Features, TrunkInputs, TrunkState


def edm_in(
    x_noisy: Float[Array, "N 3"], t: Float[Array, ""], sigma_data: float
) -> Float[Array, "N 3"]:
    """Scale noisy coordinates for the denoiser's input (`c_in * x_noisy`)."""
    return x_noisy / jnp.sqrt(t**2 + sigma_data**2)


def edm_out(
    x_noisy: Float[Array, "N 3"],
    r_update: Float[Array, "N 3"],
    t: Float[Array, ""],
    sigma_data: float,
) -> Float[Array, "N 3"]:
    """Combine noisy coordinates and denoiser output (`c_skip * x_noisy + c_out * r_update`)."""
    scale = sigma_data**2 + t**2
    return sigma_data**2 / scale * x_noisy + sigma_data * t / jnp.sqrt(scale) * r_update


class FourierEmbedding(eqx.Module):
    """Compute `cos(2π (t w + b))` with fixed random `w` and `b`."""

    weight: Float[Array, " C"]
    bias: Float[Array, " C"]

    def __call__(self, t: Float[Array, ""]) -> Float[Array, " C"]:
        return jnp.cos(2 * jnp.pi * (t * self.weight + self.bias))


class DiffusionConditioning(eqx.Module):
    """AF3 Algorithm 21, whose `pair` runs once per trunk output and whose `single`
    conditions on the noise level at every step."""

    norm_z: LayerNorm
    linear_z: Linear  # [z_trunk, relative positions] -> Cz
    transitions_z: tuple[Transition, ...]
    norm_s: LayerNorm
    linear_s: Linear  # [s_trunk, s_inputs] -> Cs
    fourier: FourierEmbedding
    norm_noise: LayerNorm
    linear_noise: Linear
    transitions_s: tuple[Transition, ...]
    sigma_data: float = eqx.field(static=True)
    # OpenDDE projects the trunk pair down to the diffusion module's width first.
    norm_z_trunk: LayerNorm | None = None
    linear_z_trunk: Linear | None = None

    def pair(
        self, z_trunk: Float[Array, "T T Cz"], relative_positions: Float[Array, "T T Cr"]
    ) -> Float[Array, "T T Cz"]:
        if self.linear_z_trunk is not None:
            z_trunk = self.linear_z_trunk(self.norm_z_trunk(z_trunk))
        z = self.linear_z(self.norm_z(jnp.concatenate([z_trunk, relative_positions], -1)))
        for transition in self.transitions_z:
            z = z + transition(z)
        return z

    def single_base(
        self, s_trunk: Float[Array, "T Cs"], s_inputs: Float[Array, "T Ci"]
    ) -> Float[Array, "T Cs"]:
        """Embed the trunk and input singles once per trunk output."""
        return self.linear_s(self.norm_s(jnp.concatenate([s_trunk, s_inputs], -1)))

    def single_step(
        self,
        s_base: Float[Array, "T Cs"],
        t: Float[Array, ""],
        extra: Float[Array, " Cs"] | Float[Array, "T Cs"] | None = None,
    ) -> Float[Array, "T Cs"]:
        """Add the noise-level embedding (and any `extra`) to `s_base` and run the transitions."""
        noise = self.fourier(jnp.log(t / self.sigma_data) / 4)
        s = s_base + self.linear_noise(self.norm_noise(noise))
        if extra is not None:
            s = s + extra
        for transition in self.transitions_s:
            s = s + transition(s)
        return s

    def single(
        self,
        s_trunk: Float[Array, "T Cs"],
        s_inputs: Float[Array, "T Ci"],
        t: Float[Array, ""],
        extra: Float[Array, " Cs"] | Float[Array, "T Cs"] | None = None,
    ) -> Float[Array, "T Cs"]:
        return self.single_step(self.single_base(s_trunk, s_inputs), t, extra=extra)


class DiffusionContext(eqx.Module):
    """The inputs to a denoising step that depend only on the trunk output."""

    s_base: Float[Array, "T Cs"]
    token_mask: Bool[Array, " T"]
    atoms: Atoms
    queries: Float[Array, "N Ca"]
    atom_single: Float[Array, "N Ca"]
    encoder_biases: Float[Array, "Le heads NW queries keys"]
    token_biases: Float[Array, "Lt heads T T"]
    decoder_biases: Float[Array, "Ld heads NW queries keys"]
    encoder_modulations: LayerModulations | None = None
    decoder_modulations: LayerModulations | None = None
    window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]] | None = None
    token_biases_masked: bool = eqx.field(static=True, default=False)
    token_biases_log2e: bool = eqx.field(static=True, default=False)
    atom_biases_masked: bool = eqx.field(static=True, default=False)
    atom_biases_log2e: bool = eqx.field(static=True, default=False)
    encoder_layers: tuple[PreparedLayer, ...] | None = None
    token_layers: tuple[PreparedLayer, ...] | None = None
    decoder_layers: tuple[PreparedLayer, ...] | None = None

    @property
    def atom_mask(self) -> Bool[Array, " N"]:
        """Return the mask of real atoms, which a sampler centres and aligns on."""
        return self.atoms.mask


class DiffusionModule(AbstractDiffusionModule[Features]):
    """The diffusion module from AF3 Algorithm 20, with EDM preconditioning."""

    conditioning: DiffusionConditioning
    encoder: AtomAttentionEncoder
    norm_s: LayerNorm
    linear_s: Linear  # conditioned single -> token width
    transformer: DiffusionTransformer
    norm_a: LayerNorm
    decoder: AtomAttentionDecoder
    # Identity for OpenFold3, which conditions on the raw relative position features.
    relative_positions: Linear | Identity = eqx.field(default_factory=Identity)

    @property
    def sigma_data(self) -> float:
        return self.conditioning.sigma_data

    def prepare(self, features: Features, inputs: TrunkInputs, state: TrunkState) -> DiffusionContext:
        return self.context(
            features.atoms,
            inputs.s_inputs,
            state.s,
            state.z,
            features.relative_positions,
            features.token_mask,
        )

    def context(
        self,
        atoms: Atoms,
        s_inputs: Float[Array, "T Ci"],
        s_trunk: Float[Array, "T Cs"],
        z_trunk: Float[Array, "T T Cz"],
        relative_position_features: Float[Array, "T T R"],
        token_mask: Bool[Array, " T"],
        *,
        extra_token_bias: Float[Array, "... T T"] | None = None,
    ) -> DiffusionContext:
        """Compute the denoising context from arrays, for any kind of token."""
        relative_positions = self.relative_positions(relative_position_features)
        z = self.conditioning.pair(z_trunk, relative_positions)
        q, c, p = self.encoder.condition(atoms, s_trunk, z)
        token_biases = self.transformer.pair_biases(z)
        if extra_token_bias is not None:
            token_biases = (token_biases + extra_token_bias).astype(token_biases.dtype)
        token_biases_masked = bool(self.transformer.layers.attention.attention.flash)
        token_biases_log2e = False
        if token_biases_masked:
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            token_biases = jnp.where(
                token_mask[None, None, None, :], token_biases.astype(jnp.bfloat16), min_bias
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

                tok_len = token_mask.shape[0]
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
        window_index = (
            self.encoder.transformer.window_index(atoms.mask)
            if self.encoder.transformer.windows == self.decoder.transformer.windows
            else None
        )
        encoder_biases = self.encoder.transformer.pair_biases(p)
        decoder_biases = self.decoder.transformer.pair_biases(p)
        atom_biases_masked = False
        atom_biases_log2e = False
        enc_attn = self.encoder.transformer.layers.attention.attention.attention
        dec_attn = self.decoder.transformer.layers.attention.attention.attention
        if (
            self.encoder.transformer.mosaic_gpu
            and self.decoder.transformer.mosaic_gpu
            and window_index is not None
            and isinstance(self.encoder.transformer.windows, CenteredWindows)
            and self.encoder.transformer.windows.queries == 32
            and self.encoder.transformer.windows.keys == 128
            and enc_attn.flash
            and dec_attn.flash
            and enc_attn.linear_q.compute_dtype == "bfloat16"
            and dec_attn.linear_q.compute_dtype == "bfloat16"
        ):
            from jfold.mosaic_gpu import is_supported

            enc_d = enc_attn.linear_q.weight.shape[-2] // enc_attn.num_heads
            dec_d = dec_attn.linear_q.weight.shape[-2] // dec_attn.num_heads
            if (
                is_supported()
                and atoms.mask.shape[0] >= 64
                and enc_d in (32, 64)
                and dec_d in (32, 64)
            ):
                log2e = math.log2(math.e)
                _, valid = window_index
                prep = lambda b: (
                    jnp.maximum(
                        jnp.where(valid[None, None, :, None, :], b.astype(jnp.float32), -1e9),
                        -1e9,
                    )
                    * log2e
                ).astype(jnp.bfloat16)
                encoder_biases = prep(encoder_biases)
                decoder_biases = prep(decoder_biases)
                atom_biases_masked = True
                atom_biases_log2e = True
        encoder_modulations = self.encoder.transformer.modulations(c)
        decoder_modulations = self.decoder.transformer.modulations(c)
        encoder_layers = (
            self.encoder.transformer.prepare_layers(encoder_biases, encoder_modulations)
            if atom_biases_log2e
            else None
        )
        token_layers = (
            self.transformer.prepare_layers(token_biases) if token_biases_log2e else None
        )
        decoder_layers = (
            self.decoder.transformer.prepare_layers(decoder_biases, decoder_modulations)
            if atom_biases_log2e
            else None
        )
        return DiffusionContext(
            s_base=self.conditioning.single_base(s_trunk, s_inputs),
            token_mask=token_mask,
            atoms=atoms,
            queries=q,
            atom_single=c,
            encoder_biases=encoder_biases,
            token_biases=token_biases,
            decoder_biases=decoder_biases,
            encoder_modulations=encoder_modulations,
            decoder_modulations=decoder_modulations,
            window_index=window_index,
            token_biases_masked=token_biases_masked,
            token_biases_log2e=token_biases_log2e,
            atom_biases_masked=atom_biases_masked,
            atom_biases_log2e=atom_biases_log2e,
            encoder_layers=encoder_layers,
            token_layers=token_layers,
            decoder_layers=decoder_layers,
        )

    def step_conditioning(
        self, context: DiffusionContext, t_hats: Float[Array, " S"]
    ) -> tuple[Float[Array, "S T Cs"], Float[Array, "S T Ct"]]:
        """Precompute the noise-conditioned single and its token projection across all steps."""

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
        """Return the denoised positions at noise level `t`."""
        atoms, sigma_data = context.atoms, self.sigma_data
        if step_cond is None:
            s = self.conditioning.single_step(context.s_base, t)
            s_proj = self.linear_s(self.norm_s(s))
        else:
            s, s_proj = step_cond
        r = edm_in(x_noisy, t, sigma_data)
        a, q = self.encoder(
            context.queries,
            context.atom_single,
            context.encoder_biases,
            atoms.atom_to_token,
            atoms.mask,
            context.token_mask.shape[0],
            r,
            modulations=context.encoder_modulations,
            window_index=context.window_index,
            pre_masked=context.atom_biases_masked,
            bias_is_log2e=context.atom_biases_log2e,
            prepared_layers=context.encoder_layers,
        )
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
            self.norm_a(a),
            q,
            context.atom_single,
            context.decoder_biases,
            atoms.atom_to_token,
            atoms.mask,
            modulations=context.decoder_modulations,
            window_index=context.window_index,
            pre_masked=context.atom_biases_masked,
            bias_is_log2e=context.atom_biases_log2e,
            prepared_layers=context.decoder_layers,
        )
        return edm_out(x_noisy, r_update, t, sigma_data)

    def _autocast(self, cast, *, diffusion: bool = False):
        if not diffusion:
            return self
        out = cast(self)
        # Keep the 3D coordinate input/output projections in float32 so small final
        # denoising steps are not quantized to bfloat16's 7-bit mantissa.
        keep = lambda d: (d.encoder.linear_r, d.decoder.linear_out)
        return eqx.tree_at(keep, out, keep(self), is_leaf=lambda x: x is None)
