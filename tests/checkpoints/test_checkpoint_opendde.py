"""Compare jfold with the released OpenDDE checkpoints (`opendde_v1`, `opendde_v2`) on a small
real complex."""

import copy

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from reference import STEPS, assert_round_trip, assert_schedule, rel_err

pytestmark = pytest.mark.checkpoint

SEQUENCES = ("MKTAYIAKQRQISFVKSHFSRQ", "GSHMLEDPV")
NUM_RECYCLES = 2
NOISE_LEVEL = 10.0
KEY = jax.random.key(0)
# A pair bound between residues 3 and 7 of the first chain and the whole second chain, and a
# site on the first chain's residues 15 and 18 near the second chain.
CONSTRAINT = {
    "pair": [
        {
            "left": [{"entity": 1, "positions": [3, 7]}],
            "right": [{"entity": 2}],
            "max_distance": 8.0,
        }
    ],
    "site": [
        {
            "source": [{"entity": 2}],
            "site": [{"entity": 1, "positions": [15, 18]}],
            "max_distance": 10.0,
        }
    ],
}


def _biotite_compat():
    """Restore the `BondList` internals that OpenDDE's featurizer uses."""
    import biotite.structure as struc

    bonds = struc.BondList
    if hasattr(bonds, "_bonds"):
        return

    def set_bonds(self, value):
        self.remove_bonds(self.copy())
        for i, j, bond_type in value:
            self.add_bond(int(i), int(j), int(bond_type))

    def max_bonds_per_atom(self):
        return int(np.bincount(self.as_array()[:, :2].ravel(), minlength=1).max())

    bonds._bonds = property(lambda self: self.as_array(), set_bonds)
    bonds._remove_redundant_bonds = lambda self: None
    bonds._get_max_bonds_per_atom = max_bonds_per_atom
    bonds._max_bonds_per_atom = property(max_bonds_per_atom, lambda self, value: None)
    bonds._atom_count = property(lambda self: self.get_atom_count())


def _configs(architecture: str):
    from jfold.pretrained.recipes import opendde

    configs = opendde.configs(architecture)
    configs.use_msa = configs.use_template = configs.use_rna_msa = False
    return configs


def _featurize(configs, constraint: dict | None) -> dict:
    from opendde.data.inference.featurizer import InferenceFeaturizer
    from opendde.data.inference.input_validation import validate_inference_jobs
    from opendde.utils.download import download_inference_cache

    _biotite_compat()
    download_inference_cache(configs)
    spec = {
        "name": "complex",
        "modelSeeds": [0],
        "sequences": [{"proteinChain": {"sequence": s, "count": 1}} for s in SEQUENCES],
    }
    if constraint is not None:
        spec["distance_constraint"] = constraint
    data, _ = InferenceFeaturizer(configs).featurize(validate_inference_jobs([spec])[0])
    return data["input_feature_dict"]


def _pad_structural(features, num: int, seed: int = 0):
    """Append `num` masked garbage structural tokens to `features`."""
    import equinox as eqx

    rng = np.random.default_rng(seed)
    tokens = features.extras
    m, t = tokens.parent.shape[0], features.asym_id.shape[0]
    rel = np.array(tokens.relative_positions)
    padded_rel = rng.standard_normal((m + num, m + num, rel.shape[-1])).astype(np.float32)
    padded_rel[:m, :m] = rel

    def append(x, garbage):
        return jnp.concatenate([x, jnp.array(garbage, x.dtype)])

    return eqx.tree_at(
        lambda f: (
            f.extras.parent,
            f.extras.role,
            f.extras.prev_parent,
            f.extras.next_parent,
            f.extras.mask,
            f.extras.relative_positions,
        ),
        features,
        (
            append(tokens.parent, rng.integers(0, t, num)),
            append(tokens.role, rng.integers(0, 7, num)),
            append(tokens.prev_parent, rng.integers(-1, t, num)),
            append(tokens.next_parent, rng.integers(-1, t, num)),
            append(tokens.mask, np.zeros(num, bool)),
            jnp.array(padded_rel),
        ),
    )


def _trunk(model, features):
    inputs = model.embed(features, key=KEY)
    state = model.trunk.init_state(inputs)
    for _ in range(NUM_RECYCLES):
        state = model.trunk(features, inputs, state, key=KEY)
    return inputs, state


@pytest.mark.parametrize(
    "name, constraint",
    [("opendde_v1", None), ("opendde_v2", None), ("opendde_v2", CONSTRAINT)],
    ids=["v1", "v2", "v2-constrained"],
)
def test_opendde(name, constraint):
    from opendde.model.opendde import update_input_feature_dict

    from jfold import pretrained
    from jfold.convert import opendde as convert
    from jfold.models import opendde
    from jfold.slots import TrunkState

    configs = _configs(name)
    reference = pretrained.upstream(name)
    feats = _featurize(configs, constraint)
    if constraint is not None:
        assert reference.constraint_embedder.distance_z_embedder.weight.abs().max() > 0
    t = update_input_feature_dict(
        reference.relative_position_encoding.generate_relp(copy.deepcopy(feats))
    )
    n_atoms = feats["ref_pos"].shape[0]
    x_noisy = 16 * np.random.default_rng(0).standard_normal((n_atoms, 3), dtype=np.float32)
    with torch.no_grad():
        s_inputs, s, z = reference.get_pairformer_output(t, N_cycle=NUM_RECYCLES)
        structural, s_inputs_st, s_st, z_st = reference.expand_to_structural_tokens(
            t, s_inputs, s, z
        )
        denoised = reference.diffusion_module(
            torch.from_numpy(x_noisy)[None],
            torch.tensor([NOISE_LEVEL]),
            structural,
            s_inputs_st,
            s_st,
            z_st,
            pair_z=None,
            p_lm=None,
            c_l=None,
        )[0]
        plddt, pae, pde, resolved = reference.confidence_head(
            input_feature_dict=t,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=z,
            pair_mask=None,
            x_pred_coords=denoised[None],
        )
        distogram = reference.distogram_head(z)

    model = convert.structure_model(reference)

    model = assert_round_trip(model)
    assert_schedule(model.sampling, reference.inference_noise_scheduler(N_step=STEPS, device="cpu"))
    f = {k: v.numpy() for k, v in feats.items() if torch.is_tensor(v)}
    if constraint is not None:
        f["distance_constraint"] = feats["constraint_feature"]["distance"].numpy()
    features = opendde.features(f)
    inputs, state = eqx.filter_jit(_trunk)(model, features)
    errors = {
        "s_inputs": rel_err(inputs.s_inputs, s_inputs),
        "s": rel_err(state.s, s),
        "z": rel_err(state.z, z),
    }

    # Run the later stages from the reference trunk so errors do not compound.
    ref_state = TrunkState(s=jnp.array(s.numpy()), z=jnp.array(z.numpy()))
    ref_inputs = jax.tree.map(lambda x: x, inputs)
    ours_s_inputs, ours_structural, _ = eqx.filter_jit(type(model.diffusion).structural_trunk)(
        model.diffusion, features, ref_inputs, ref_state
    )
    errors |= {
        "structural s_inputs": rel_err(ours_s_inputs, s_inputs_st),
        "structural s": rel_err(ours_structural.s, s_st),
        "structural z": rel_err(ours_structural.z, z_st),
    }
    context = eqx.filter_jit(lambda m, *a: m.diffusion.prepare(*a))(model, features, ref_inputs, ref_state)
    ours = model.diffusion(context, jnp.array(x_noisy), jnp.array(NOISE_LEVEL))
    errors["denoised"] = rel_err(ours, denoised)
    # Masked structural tokens must not change the outputs.
    padded = _pad_structural(features, 9)
    context = eqx.filter_jit(lambda m, *a: m.diffusion.prepare(*a))(model, padded, ref_inputs, ref_state)
    padded_out = model.diffusion(context, jnp.array(x_noisy), jnp.array(NOISE_LEVEL))
    errors["denoised, padded"] = rel_err(padded_out, denoised)
    conf = model.confidence_logits(
        features, ref_inputs, ref_state, jnp.array(denoised.numpy()), key=KEY
    )
    errors |= {
        "pae": rel_err(conf.pae, pae[0]),
        "pde": rel_err(conf.pde, pde[0]),
        "plddt": rel_err(conf.plddt, plddt[0]),
        "resolved": rel_err(conf.resolved, resolved[0]),
        "distogram": rel_err(model.distogram(ref_state.z), distogram),
    }
    print(errors)
    tolerances = {"s_inputs": 1e-4, "denoised": 1e-4, "denoised, padded": 1e-4, "distogram": 1e-4}
    for stage, error in errors.items():
        assert error < tolerances.get(stage, 1e-3), (stage, error)
