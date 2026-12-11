"""Test the diffusion transformer against each upstream PyTorch implementation."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
import torch
from reference import assert_finite, mask, pad, randomize, rel_err

from jfold.convert import boltz, openfold3, protenix

NUM_TOKENS = 10
C_A, C_S, C_Z = 16, 12, 8
HEADS, DEPTH = 2, 2


def _boltz2(post_layer_norm):
    from boltz.model.modules.transformersv2 import DiffusionTransformer

    m = DiffusionTransformer(
        depth=DEPTH, heads=HEADS, dim=C_A, dim_single_cond=C_S, post_layer_norm=post_layer_norm
    )
    # Boltz-2's diffusion conditioning holds each layer's pair-bias projection.
    m.proj_z = torch.nn.ModuleList(
        torch.nn.Sequential(torch.nn.LayerNorm(C_Z), torch.nn.Linear(C_Z, HEADS, bias=False))
        for _ in range(DEPTH)
    )

    def run(a, s, z, mask):
        bias = torch.cat([p(z) for p in m.proj_z], dim=-1)
        return m(a, s, bias=bias, mask=mask)

    return m, run, lambda m: boltz.diffusion_transformer(m, proj_z=m.proj_z)


def _promera():
    from promera.model.transformers import DiffusionTransformer

    m = DiffusionTransformer(
        depth=DEPTH, heads=HEADS, dim=C_A, dim_single_cond=C_S, dim_pairwise=C_Z
    )
    return m, lambda a, s, z, mask: m(a, s, z, mask=mask), boltz.diffusion_transformer


def _protenix_lineage(module):
    m = module.DiffusionTransformer(c_a=C_A, c_s=C_S, c_z=C_Z, n_blocks=DEPTH, n_heads=HEADS)
    return m, lambda a, s, z, mask: m(a, s, z), protenix.diffusion_transformer


def _openfold3():
    from jopenfold3._vendor.openfold3.core.model.layers.diffusion_transformer import (
        DiffusionTransformer,
    )

    m = DiffusionTransformer(
        c_a=C_A,
        c_s=C_S,
        c_z=C_Z,
        c_hidden=C_A // HEADS,
        no_heads=HEADS,
        no_blocks=DEPTH,
        n_transition=2,
        use_ada_layer_norm=True,
        n_query=None,
        n_key=None,
        inf=1e9,
    )
    return m, lambda a, s, z, mask: m(a, s, z, mask=mask), openfold3.diffusion_transformer


def _protenix():
    import protenix.model.modules.transformer as module

    return _protenix_lineage(module)


def _opendde():
    import opendde.model.modules.transformer as module

    return _protenix_lineage(module)


def _mol1():
    import mol.model.modules.transformer as module

    return _protenix_lineage(module)


CASES = {
    "boltz2": lambda: _boltz2(post_layer_norm=False),
    "boltz2-post-norm": lambda: _boltz2(post_layer_norm=True),
    "promera": _promera,
    "protenix": _protenix,
    "opendde": _opendde,
    "mol1": _mol1,
    "openfold3": _openfold3,
}


@eqx.filter_jit
def _forward(model, a, s, z, mask):
    return model(a, s, model.pair_biases(z), mask)


@eqx.filter_jit
def _input_grads(model, a, s, z, mask, num_real):
    """Return the gradients of the real tokens' outputs with respect to every input."""

    def loss(a, s, z):
        return _forward(model, a, s, z, mask)[:num_real].sum()

    return jax.grad(loss, argnums=(0, 1, 2))(a, s, z)


@pytest.mark.parametrize("padding", [0, 3], ids=["unpadded", "padded"])
@pytest.mark.parametrize("case", CASES)
def test_diffusion_transformer_matches_reference(case, padding):
    """Check that jfold matches the upstream on the real tokens with masked garbage appended."""
    module, run_reference, convert = CASES[case]()
    randomize(module, seed=0)
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(1, NUM_TOKENS, C_A, generator=gen)
    s = torch.randn(1, NUM_TOKENS, C_S, generator=gen)
    z = torch.randn(1, NUM_TOKENS, NUM_TOKENS, C_Z, generator=gen)
    with torch.no_grad():
        ref = run_reference(a, s, z, torch.ones(1, NUM_TOKENS))

    model = convert(module)
    a_in = pad(a[0].numpy(), padding, axes=(0,))
    s_in = pad(s[0].numpy(), padding, axes=(0,))
    z_in = pad(z[0].numpy(), padding, axes=(0, 1))
    token_mask = mask(NUM_TOKENS, padding)
    out = _forward(model, a_in, s_in, z_in, token_mask)

    assert rel_err(out[:NUM_TOKENS], ref[0]) < 1e-5
    assert_finite((out, _input_grads(model, a_in, s_in, z_in, token_mask, NUM_TOKENS)))


@pytest.mark.parametrize("compute_dtype", [None, "bfloat16"], ids=["fp32", "bf16"])
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("shape", [(7, 7), (3, 4, 5)], ids=["pair", "windows"])
def test_pair_biases_match_each_layer(compute_dtype, affine, shape):
    """Check that the folded pair biases equal each layer's `linear(norm(z))`."""
    from jfold.blocks.diffusion import DiffusionTransformer
    from jfold.nn import LayerNorm, Linear, PairBias

    layers, heads, c = 3, 2, 8
    k = jax.random.split(jax.random.key(0), 5)
    norm = LayerNorm(
        jax.random.normal(k[0], (layers, c)) if affine else None,
        jax.random.normal(k[1], (layers, c)) if affine else None,
    )
    linear = Linear(
        jax.random.normal(k[2], (layers, heads, c)),
        jax.random.normal(k[3], (layers, heads)) if affine else None,
        compute_dtype=compute_dtype,
    )
    transformer = DiffusionTransformer(pair_bias=PairBias(norm, linear), layers=None)
    z = 3.0 * jax.random.normal(k[4], (*shape, c)) + 1.0
    if compute_dtype is not None:
        z = z.astype(jnp.dtype(compute_dtype))
    expected = jax.vmap(lambda pair_bias: pair_bias(z))(transformer.pair_bias)
    out = transformer.pair_biases(z)
    assert out.shape == (layers, heads, *shape) and out.dtype == expected.dtype
    assert rel_err(out, expected) < (1e-5 if compute_dtype is None else 2e-2)


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="cuDNN flash attention needs a GPU")
@pytest.mark.parametrize("padding", [0, 3], ids=["unpadded", "padded"])
@pytest.mark.parametrize("case", ["opendde", "openfold3", "boltz2"])
def test_diffusion_transformer_autocast_flash_and_vmap(case, padding):
    """Check bfloat16 + flash cuDNN attention, precomputed modulations and vmap over samples."""
    from jfold.model import autocast

    module, _, convert = CASES[case]()
    randomize(module, seed=0)
    ref_model = convert(module)
    fast_model = autocast(ref_model, "bfloat16", flash=True, cast_weights=True)
    assert fast_model.layers.attention.attention.flash
    assert fast_model.layers.attention.attention.linear_q.weight.dtype == jnp.bfloat16

    k = jax.random.split(jax.random.key(3), 3)
    a_in = pad(jax.random.normal(k[0], (NUM_TOKENS, C_A)), padding, axes=(0,))
    s_in = pad(jax.random.normal(k[1], (NUM_TOKENS, C_S)), padding, axes=(0,))
    z_in = pad(jax.random.normal(k[2], (NUM_TOKENS, NUM_TOKENS, C_Z)), padding, axes=(0, 1))
    token_mask = mask(NUM_TOKENS, padding)

    ref_out = _forward(ref_model, a_in, s_in, z_in, token_mask)
    fast_out = _forward(fast_model, a_in, s_in, z_in, token_mask)
    assert rel_err(fast_out[:NUM_TOKENS], ref_out[:NUM_TOKENS]) < 5e-2

    # Batched over samples sharing `s`, `biases` and `mask` (as in multi-sample diffusion).
    a_batch = jnp.stack([a_in, -0.5 * a_in, 0.7 * a_in])
    biases = fast_model.pair_biases(z_in)
    mods = fast_model.modulations(s_in)
    batched_out = eqx.filter_jit(
        lambda m, ab: jax.vmap(lambda a: m(a, s_in, biases, token_mask, modulations=mods))(ab)
    )(fast_model, a_batch)
    assert rel_err(batched_out[0, :NUM_TOKENS], fast_out[:NUM_TOKENS]) < 1e-2
    assert_finite((fast_out, batched_out, _input_grads(fast_model, a_in, s_in, z_in, token_mask, NUM_TOKENS)))
