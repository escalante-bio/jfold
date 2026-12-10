"""OpenDDE, a Protenix-derived model whose diffusion runs on structural tokens, such as a
backbone and a side-chain token per residue. `StructuralDiffusion` expands the residue
trunk's outputs to these tokens, which are stored in the features' `extras`."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from jfold.blocks.atoms import Atoms
from jfold.blocks.denoiser import DiffusionContext, DiffusionModule
from jfold.blocks.inputs import relative_position_features
from jfold.blocks.pairformer import PairformerStack
from jfold.model import autocast as _autocast
from jfold.models import protenix
from jfold.models.common import arrays
from jfold.nn import LayerNorm, Linear, to_float32
from jfold.slots import AbstractDiffusionModule, Features, TrunkInputs, TrunkState

# The class of each role in `opendde.data.tokenizer.STRUCTURAL_TOKEN_ROLES`. Class 0 is a
# backbone (protein, DNA or RNA), 1 a protein side chain, 2 a nucleotide base and 3 an atom.
ROLE_CLASS = (3, 0, 1, 0, 2, 0, 2)
# The role-pair category of each (row class, column class) pair, with 7 for any other pair.
ROLE_PAIR = ((0, 1, 4, 7), (2, 3, 7, 7), (5, 7, 6, 7), (7, 7, 7, 7))


class StructuralTokens(eqx.Module):
    """Structural tokens, each with a parent residue, a role and its parent's chain
    neighbours."""

    parent: Int[Array, " M"]
    role: Int[Array, " M"]
    prev_parent: Int[Array, " M"]
    next_parent: Int[Array, " M"]
    mask: Bool[Array, " M"]
    atoms: Atoms
    relative_positions: Float[Array, "M M R"]


class StructuralPairFeatures(eqx.Module):
    """Boolean relations between structural tokens and their role-pair category."""

    same_parent: Bool[Array, "M M"]
    twin: Bool[Array, "M M"]  # backbone with side chain or base of the same residue
    prev_backbone: Bool[Array, "M M"]  # backbone pair, column's parent precedes row's
    next_backbone: Bool[Array, "M M"]
    role_pair: Int[Array, "M M"]  # 0-6 for backbone/side chain/base pairs, 7 otherwise

    @classmethod
    def build(cls, tokens: StructuralTokens, asym_id: Int[Array, " T"]):
        parent = tokens.parent
        role_class = jnp.array(ROLE_CLASS)[tokens.role]
        backbone, other = role_class == 0, (role_class == 1) | (role_class == 2)
        chain = asym_id[parent]
        same_parent = parent[:, None] == parent[None, :]
        backbone_pair = backbone[:, None] & backbone[None, :] & (chain[:, None] == chain[None, :])
        return cls(
            same_parent=same_parent,
            twin=same_parent
            & ((backbone[:, None] & other[None, :]) | (other[:, None] & backbone[None, :])),
            prev_backbone=backbone_pair & (tokens.prev_parent[:, None] == parent[None, :]),
            next_backbone=backbone_pair & (tokens.next_parent[:, None] == parent[None, :]),
            role_pair=jnp.array(ROLE_PAIR)[role_class[:, None], role_class[None, :]],
        )

    def flags(self) -> Float[Array, "M M 4"]:
        return jnp.stack(
            [self.same_parent, self.twin, self.prev_backbone, self.next_backbone], -1
        ).astype(jnp.float32)


class PairEmbedding(eqx.Module):
    """A sum of learned vectors, one per pair relation."""

    flags: Float[Array, "4 2 C"]
    role_pair: Float[Array, "8 C"]

    def __call__(self, pair: StructuralPairFeatures) -> Float[Array, "M M C"]:
        f = pair.flags()
        off, on = self.flags[:, 0], self.flags[:, 1]
        return off.sum(0) + jnp.einsum("ijf,fc->ijc", f, on - off) + self.role_pair[pair.role_pair]


class StructuralTokenExpander(eqx.Module):
    """Expand residue trunk outputs to structural tokens, also returning their attention
    bias."""

    single_inputs_role: Float[Array, "R Ci"]
    single_role: Float[Array, "R Cs"]
    single_norm: LayerNorm
    single_hidden: Linear
    single_out: Linear
    pair_projection: Float[Array, "R R Cz Cz"]  # [row role, column role, out, in]
    pair_embedding: PairEmbedding
    attention_bias: PairEmbedding  # one channel

    def __call__(
        self,
        tokens: StructuralTokens,
        asym_id: Int[Array, " T"],
        s_inputs: Float[Array, "T Ci"],
        s: Float[Array, "T Cs"],
        z: Float[Array, "T T Cz"],
    ) -> tuple[
        Float[Array, "M Ci"], Float[Array, "M Cs"], Float[Array, "M M Cz"], Float[Array, "M M"]
    ]:
        parent, role = tokens.parent, tokens.role
        dtypes = (s.dtype, z.dtype)
        s_inputs = s_inputs[parent] + self.single_inputs_role[role]
        s = s[parent]
        s = s + self.single_out(jax.nn.silu(self.single_hidden(self.single_norm(s))))
        s = s + self.single_role[role]
        pair = StructuralPairFeatures.build(tokens, asym_id)
        z = z[parent][:, parent] + self._project(z, parent, role) + self.pair_embedding(pair)
        # A bfloat16 trunk's s and z stay bfloat16, as upstream's expander returns them.
        s, z = s.astype(dtypes[0]), z.astype(dtypes[1])
        return s_inputs, s, z, self.attention_bias(pair)[..., 0]

    def _project(
        self,
        z_res: Float[Array, "T T Cz"],
        parent: Int[Array, " M"],
        role: Int[Array, " M"],
    ) -> Float[Array, "M M Cz"]:
        """Project each pair by the weights of its (row role, column role), operating on the
        residue pair `z_res` per active role pair instead of multiplying the expanded pair for
        every role. A bfloat16 pair is projected as upstream's autocast linear does: in
        bfloat16, accumulating in float32."""
        num_roles = self.pair_projection.shape[0]
        has_role = jax.vmap(lambda r: (role == r).any())(jnp.arange(num_roles))

        def by_role_pair(delta, rc):
            r, c = rc // num_roles, rc % num_roles

            def project(d):
                weight = self.pair_projection[r, c].astype(z_res.dtype)
                proj_res = jnp.einsum(
                    "ijc,oc->ijo", z_res, weight, preferred_element_type=jnp.float32
                ).astype(z_res.dtype)
                mask = (role == r)[:, None] & (role == c)[None, :]
                return jnp.where(mask[..., None], proj_res[parent][:, parent], d)

            return jax.lax.cond(has_role[r] & has_role[c], project, lambda d: d, delta), None

        out_shape = (parent.shape[0], parent.shape[0], z_res.shape[-1])
        delta, _ = jax.lax.scan(
            by_role_pair, jnp.zeros(out_shape, z_res.dtype), jnp.arange(num_roles * num_roles)
        )
        return delta


class StructuralDiffusion(AbstractDiffusionModule[Features]):
    """OpenDDE's diffusion slot, which expands, refines and denoises on structural tokens."""

    expander: StructuralTokenExpander
    diffusion: DiffusionModule
    refiner: PairformerStack | None = None

    def structural_trunk(
        self, features: Features, inputs: TrunkInputs, state: TrunkState
    ) -> tuple[Float[Array, "M Ci"], TrunkState, Float[Array, "M M"]]:
        """Return `s_inputs`, the refined single and pair, and the attention bias on
        structural tokens."""
        tokens = features.extras
        s_inputs, s, z, bias = self.expander(
            tokens, features.asym_id, inputs.s_inputs, state.s, state.z
        )
        if self.refiner is not None:
            # The context is built without a key, so a refiner with dropout enabled raises
            # an error instead of reusing one dropout mask every time.
            m_len = s.shape[0]
            pad = -m_len % 64 if (self.refiner.layers.tri_mul_out.mosaic_gpu and m_len >= 64) else 0
            if pad:
                s_p, z_p = self.refiner(
                    jnp.pad(s, [(0, pad), (0, 0)]),
                    jnp.pad(z, [(0, pad), (0, pad), (0, 0)]),
                    jnp.pad(tokens.mask, [(0, pad)]),
                    jnp.pad(bias, [(0, pad), (0, pad)])[None],
                )
                s, z = s_p[:m_len], z_p[:m_len, :m_len]
            else:
                s, z = self.refiner(s, z, tokens.mask, bias[None])
        return s_inputs, TrunkState(s=s, z=z), bias

    def prepare(
        self, features: Features, inputs: TrunkInputs, state: TrunkState
    ) -> DiffusionContext:
        tokens = features.extras
        s_inputs, state, bias = self.structural_trunk(features, inputs, state)
        if self.diffusion.conditioning.linear_z.compute_dtype == "bfloat16":
            s_inputs, s, bias = to_float32((s_inputs, state.s, bias))
            z = state.z
        else:
            s_inputs, state, bias = to_float32((s_inputs, state, bias))
            s, z = state.s, state.z
        return self.diffusion.context(
            tokens.atoms,
            s_inputs,
            s,
            z,
            tokens.relative_positions,
            tokens.mask,
            extra_token_bias=bias[None, None],
        )

    def step_conditioning(self, context: DiffusionContext, t_hats: Float[Array, " S"]):
        return self.diffusion.step_conditioning(context, t_hats)

    def __call__(
        self,
        context: DiffusionContext,
        x_noisy: Float[Array, "N 3"],
        t: Float[Array, ""],
        step_cond=None,
    ) -> Float[Array, "N 3"]:
        return self.diffusion(context, x_noisy, t, step_cond)

    def _autocast(self, cast, *, diffusion: bool = False):
        return dataclasses.replace(
            self,
            expander=cast(self.expander),
            refiner=None if self.refiner is None else cast(self.refiner),
            diffusion=self.diffusion._autocast(cast, diffusion=diffusion),
        )


def features(f: dict) -> Features:
    """Build Protenix's `Features` with OpenDDE's structural tokens as `extras` and any
    `distance_constraint` as `pair_features`."""
    residues = protenix.features(f)
    a = arrays(f)
    parent = a["parent_residue_idx"]
    return eqx.tree_at(
        lambda features: (features.pair_features, features.extras),
        residues,
        (
            a.get("distance_constraint"),
            StructuralTokens(
                parent=parent,
                role=a["subtoken_role_id"],
                prev_parent=a["prev_parent_residue_idx"],
                next_parent=a["next_parent_residue_idx"],
                mask=jnp.ones(parent.shape[0], bool),
                atoms=eqx.tree_at(
                    lambda atoms: atoms.atom_to_token,
                    residues.atoms,
                    a["atom_to_structural_token_idx"],
                ),
                relative_positions=relative_position_features(
                    a["asym_id"][parent],
                    a["residue_index"][parent],
                    a["entity_id"][parent],
                    a["structural_token_index"],
                    a["sym_id"][parent],
                ),
            ),
        ),
        is_leaf=lambda x: x is None,
    )


def autocast[M: eqx.Module](
    model: M,
    dtype: str | None = "bfloat16",
    *,
    flash: bool | None = None,
    cast_weights: bool | None = None,
    diffusion: bool = False,
    confidence: bool = False,
    mosaic_gpu: bool = False,
    fp8: bool = False,
) -> M:
    """Alias for `jfold.model.autocast` on an OpenDDE model: computes linear layers of the
    trunk and the structural token expander and refiner in `dtype`, keeping the input
    embedder in float32 (and the diffusion denoiser / confidence head unless `diffusion` /
    `confidence` are True)."""
    return _autocast(
        model,
        dtype,
        flash=flash,
        cast_weights=cast_weights,
        diffusion=diffusion,
        confidence=confidence,
        mosaic_gpu=mosaic_gpu,
        fp8=fp8,
    )
