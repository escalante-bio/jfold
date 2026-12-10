"""The `StructureModel` that every jfold model is built as, and the AF3 recycling trunk."""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from jfold.blocks.confidence import PairHead
from jfold.blocks.diffusion import DiffusionTransformer
from jfold.blocks.msa import (
    AbstractMSAModule,
    OuterProductMean,
    PairWeightedAveraging,
    ProjectedOuterProductMean,
)
from jfold.blocks.pairformer import (
    AbstractPairformer,
    TriangleAttention,
    with_flash_triangle_attention,
)
from jfold.blocks.templates import TemplateEmbedder
from jfold.nn import (
    FP8Weight,
    LayerNorm,
    Linear,
    fuse_linears,
    keep_dtypes,
    split_key,
    to_float32,
    with_compute_dtype,
)
from jfold.sampling import StructureSampler, UpstreamSampler
from jfold.sampling.schedules import Schedule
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


class Recycle(eqx.Module):
    """Return `init + linear(norm(previous))`."""

    norm: LayerNorm
    linear: Linear

    def __call__(self, init: Float[Array, "... C"], previous: Float[Array, "... C"]):
        return init + self.linear(self.norm(previous))


class Trunk(AbstractTrunk[Features]):
    """Run one pass of AF3's recycling trunk (Algorithm 1, lines 8-13)."""

    recycle_s: Recycle
    recycle_z: Recycle
    pairformer: AbstractPairformer
    templates: TemplateEmbedder | None = None
    msa: AbstractMSAModule | None = None

    def init_state(self, inputs: TrunkInputs, *, key: PRNGKeyArray | None = None) -> TrunkState:
        return TrunkState(s=jnp.zeros_like(inputs.s_init), z=jnp.zeros_like(inputs.z_init))

    def __call__(
        self,
        features: Features,
        inputs: TrunkInputs,
        state: TrunkState,
        *,
        key: PRNGKeyArray | None = None,
    ) -> TrunkState:
        k_templates, k_msa, k_pairformer = split_key(key, 3)
        mask = features.token_mask
        z = self.recycle_z(inputs.z_init, state.z)
        if self.templates is not None and features.template_features is not None:
            z = z + self.templates(
                z, features.template_features, features.template_mask, mask, key=k_templates
            )
        if self.msa is not None and features.msa_features is not None:
            _, z = self.msa(
                z, features.msa_features, inputs.s_inputs, features.msa_mask, mask, key=k_msa
            )
        s = self.recycle_s(inputs.s_init, state.s)
        s, z = self.pairformer(s, z, mask, key=k_pairformer)
        return TrunkState(s=s, z=z)


class StructureModel[F](eqx.Module):
    """A structure model whose parts are slots that all read the same features `F`:

        inputs, state = model.run_trunk(features, num_passes=4, key=k)
        coords = model.structure_sampler(features, inputs, state).sample(k)
        logits = model.confidence_logits(features, inputs, state, coords, key=k)

    To run the trunk passes yourself, call the trunk slot the way `run_trunk` does:

        inputs = model.embed(features, key=k)
        state = model.trunk.init_state(inputs, key=k)
        state = model.trunk(features, inputs, state, key=k)  # one pass, repeat as needed
        state = model.trunk.finish(features, state, key=k)
    """

    input_embedder: AbstractInputEmbedder[F]
    trunk_init: AbstractTrunkInit[F]
    trunk: AbstractTrunk[F]
    diffusion: AbstractDiffusionModule[F]
    distogram: PairHead
    confidence: AbstractConfidenceModule[F] | None = None
    sampling: UpstreamSampler | None = None

    def embed(self, features: F, *, key: PRNGKeyArray | None = None) -> TrunkInputs:
        """Compute the trunk inputs that every pass reads."""
        return self.trunk_init(features, self.input_embedder(features), key=key)

    def run_trunk(self, features: F, *, num_passes: int, key: PRNGKeyArray):
        """Run `embed`, `init_state`, `num_passes` trunk passes under `lax.scan`, and
        `finish`, returning the trunk inputs and final state."""
        if num_passes < 1:
            raise ValueError(f"num_passes must be at least 1, got {num_passes}")
        k_embed, k_init, k_passes, k_finish = jax.random.split(key, 4)
        inputs = self.embed(features, key=k_embed)
        state = self.trunk.init_state(inputs, key=k_init)

        def one_pass(state, k):
            return keep_dtypes(self.trunk(features, inputs, state, key=k), state), None

        state, _ = jax.lax.scan(one_pass, state, jax.random.split(k_passes, num_passes))
        return inputs, self.trunk.finish(features, state, key=k_finish)

    def structure_sampler(
        self,
        features: F,
        inputs: TrunkInputs,
        state: TrunkState,
        *,
        num_steps: int | None = None,
        schedule: Schedule | None = None,
        **changes,
    ) -> StructureSampler:
        """Build a structure sampler from the finished trunk `state`, with keyword `changes`
        overriding any upstream sampler setting."""
        context = self.diffusion.prepare(features, inputs, state)
        settings = dataclasses.replace(self.sampling.settings(num_steps, schedule=schedule), **changes)
        gammas = jnp.where(settings.sigmas[1:] > settings.gamma_min, settings.gamma_0, 0.0)
        t_hats = settings.sigmas[:-1] * (1 + gammas)
        step_inputs = self.diffusion.step_conditioning(context, t_hats)
        return StructureSampler(
            denoise=eqx.Partial(self.diffusion, context),
            atom_mask=context.atom_mask.astype(jnp.float32),
            settings=settings,
            step_inputs=step_inputs,
        )

    def confidence_logits(
        self,
        features: F,
        inputs: TrunkInputs,
        state: TrunkState,
        coords: Float[Array, "N 3"],
        *,
        key: PRNGKeyArray | None = None,
    ) -> ConfidenceLogits:
        """Return the confidence logits for the structure `coords`."""
        if self.confidence is None:
            raise NotImplementedError("this model has no confidence head")
        # A bfloat16 trunk's outputs enter the head in float32, as upstream's `skip_amp` casts them.
        return self.confidence(features, to_float32(inputs), to_float32(state), coords, key=key)


def _with_flash[M](module: M, flash: bool) -> M:
    """Set `flash` on every module with a `flash` field (`TriangleAttention`, `Attention`,
    `ESMC`)."""
    is_flash = lambda x: (
        isinstance(x, eqx.Module) and any(f.name == "flash" for f in dataclasses.fields(x))
    )
    return jax.tree.map(
        lambda x: dataclasses.replace(x, flash=flash) if is_flash(x) else x,
        with_flash_triangle_attention(module, flash),
        is_leaf=is_flash,
    )


def _precompute_node(node: eqx.Module, mosaic_gpu: bool, *, fp8: bool = False) -> eqx.Module:
    """Apply (or clear) static inference-time weight fusions, norm foldings, and optional
    Hopper FP8 weight quantization once during model transformation."""
    if isinstance(node, TriangleAttention):
        att = node.attention
        if (
            mosaic_gpu
            and node.flash
            and att.linear_g is not None
            and att.linear_q.compute_dtype == "bfloat16"
        ):
            qkvg = fuse_linears(att.linear_q, att.linear_k, att.linear_v, att.linear_g)
            log2e = math.log2(math.e)
            lb = node.linear_bias
            bias_log2e = dataclasses.replace(
                lb,
                weight=(lb.weight.astype(jnp.float32) * log2e).astype(lb.weight.dtype),
                bias=None
                if lb.bias is None
                else (lb.bias.astype(jnp.float32) * log2e).astype(lb.bias.dtype),
            )
            fp8_qkvg = FP8Weight.from_linear(qkvg) if fp8 else None
            return dataclasses.replace(
                node, fused_qkvg=qkvg, bias_log2e=bias_log2e, fp8_qkvg=fp8_qkvg
            )
        return dataclasses.replace(node, fused_qkvg=None, bias_log2e=None, fp8_qkvg=None)
    if isinstance(node, PairWeightedAveraging):
        return dataclasses.replace(
            node,
            fused_vg=fuse_linears(node.linear_v, node.linear_g) if mosaic_gpu else None,
        )
    if isinstance(node, (OuterProductMean, ProjectedOuterProductMean)):
        return dataclasses.replace(
            node,
            fused_ab=fuse_linears(node.linear_a, node.linear_b) if mosaic_gpu else None,
        )
    if isinstance(node, DiffusionTransformer):
        if mosaic_gpu:
            return node.with_precomputed()
        return dataclasses.replace(
            node,
            folded_modulations=None,
            fused_qkvg=None,
            fused_qg=None,
            fused_kv=None,
            fused_ab=None,
        )
    if hasattr(node, "_precompute_inference"):
        try:
            return node._precompute_inference(mosaic_gpu, fp8=fp8)
        except TypeError:
            return node._precompute_inference(mosaic_gpu)
    return node


def _with_mosaic_gpu[M](module: M, mosaic_gpu: bool, *, fp8: bool = False) -> M:
    """Recursively set `mosaic_gpu` on every module with a `mosaic_gpu` field (`LayerNorm`,
    `Transition`, `SwiGLU`, `TriangleMultiplication`, `TriangleAttention`,
    `DiffusionTransformer`) and apply static inference-time weight fusions/foldings."""

    def recurse(node):
        if isinstance(node, eqx.Module):
            changes = {}
            for f in dataclasses.fields(node):
                if f.name == "mosaic_gpu":
                    changes["mosaic_gpu"] = mosaic_gpu
                else:
                    val = getattr(node, f.name)
                    new_val = recurse(val)
                    if new_val is not val:
                        changes[f.name] = new_val
            out = dataclasses.replace(node, **changes) if changes else node
            return _precompute_node(out, mosaic_gpu, fp8=fp8)
        if isinstance(node, tuple):
            return tuple(recurse(x) for x in node)
        if isinstance(node, list):
            return [recurse(x) for x in node]
        if isinstance(node, dict):
            return {k: recurse(v) for k, v in node.items()}
        return node

    return recurse(module)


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
    """Return `model` with its trunk (and any trunk-precision diffusion pre-refiner, such as
    OpenDDE's) computing linear layers in `dtype`, keeping the input embedder and distogram
    in float32. The diffusion denoiser and confidence module stay in float32 unless
    `diffusion` / `confidence` are True (keeping 3D coordinate boundaries and final confidence
    logit readouts in float32).

    With `flash`, triangle attention, `Attention` (including the diffusion transformer) and
    ESMC attention run with cuDNN's flash attention in bfloat16 (and `LocalAttention` runs in
    bfloat16). With `cast_weights`, linear weights in those parts are also stored in `dtype`
    to halve their device memory. With `mosaic_gpu`, gated projections, triangle attention,
    and diffusion attention use fused Hopper (SM90) Pallas Mosaic GPU kernels with automatic
    pure-JAX fallback on other devices or unaligned shapes. With `fp8` (implies `mosaic_gpu`),
    trunk `TriangleMultiplication`, `TriangleAttention` QKVG, and `Transition` up-projections
    use row-wise × channel-wise `float8_e4m3fn`.

    When `mosaic_gpu` or `fp8` is enabled, `flash` and `cast_weights` default to True unless
    explicitly set to False."""
    if fp8:
        mosaic_gpu = True
    if flash is None:
        flash = mosaic_gpu
    if cast_weights is None:
        cast_weights = mosaic_gpu
    cast = lambda p, use_fp8=False: _with_mosaic_gpu(
        _with_flash(with_compute_dtype(p, dtype, cast_weights=cast_weights), flash),
        mosaic_gpu,
        fp8=use_fp8,
    )
    if not isinstance(model, StructureModel):
        return cast(model, fp8)
    conf = (
        model.confidence._autocast(cast)
        if confidence and model.confidence is not None
        else model.confidence
    )
    return dataclasses.replace(
        model,
        trunk_init=cast(model.trunk_init),
        trunk=cast(model.trunk, fp8),
        diffusion=None
        if model.diffusion is None
        else model.diffusion._autocast(cast, diffusion=diffusion),
        confidence=conf,
    )
