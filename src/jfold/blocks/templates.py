"""The template embedder of AF3 Algorithm 16, which runs each template with the trunk
pair through a pair-only Pairformer stack and averages the results."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from jfold.blocks.pairformer import PairformerStack
from jfold.nn import LayerNorm, Linear


class TemplateEmbedder(eqx.Module):
    norm_z: LayerNorm
    linear_z: Linear  # Cz -> Ct
    linear_features: Linear  # template feature vector -> Ct
    stack: PairformerStack  # layers with no single track
    norm_v: LayerNorm
    linear_u: Linear  # Ct -> Cz
    # Boltz-2 adds each template's stack input to its already residual output.
    add_stack_input: bool = eqx.field(static=True, default=False)

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        template_features: Float[Array, "N T T F"],
        template_mask: Bool[Array, " N"],
        mask: Bool[Array, " T"],
        *,
        key: PRNGKeyArray | None = None,
    ) -> Float[Array, "T T Cz"]:
        def run(_):
            base = self.linear_z(self.norm_z(z))

            def one_template(features, k):
                v = base + self.linear_features(features)
                _, out = self.stack(None, v, mask, key=k)
                return self.norm_v(out + v if self.add_stack_input else out)

            num = template_features.shape[0]
            keys = None if key is None else jax.random.split(key, num)
            v = jax.vmap(one_template)(template_features, keys)
            weights = template_mask.astype(v.dtype)[:, None, None, None]
            u = (v * weights).sum(0) / jnp.maximum(template_mask.sum(), 1)
            # The barrier keeps the average out of `linear_u`'s matmul. With a constant mask,
            # XLA's GPU Triton GEMM fusion (JAX 0.12) folds them together and gets it wrong.
            return self.linear_u(jax.lax.optimization_barrier(jax.nn.relu(u)))

        def empty(_):
            dtype = (
                jnp.dtype(self.linear_u.compute_dtype)
                if self.linear_u.compute_dtype is not None
                else jnp.promote_types(z.dtype, self.linear_u.weight.dtype)
            )
            out = jnp.zeros_like(z, dtype=dtype)
            return out if self.linear_u.bias is None else out + self.linear_u.bias.astype(dtype)

        return jax.lax.cond(template_mask.any(), run, empty, None)
