"""Featurize proteins for OpenDDE, which follows Mol-1 and adds the structural tokens its
diffusion runs on. Templates are rejected because OpenDDE's inference only takes them as
search hits to realign. See `docs/upstream-featurization/protenix.md`, section 3.

`opendde_v2` also takes `DistanceConstraints`, which add the tensor upstream builds from a
job's `distance_constraint`.

An `X` marks a masked residue, whose backbone the model designs. As upstream's
`opendde.data.design` does, it keeps only the backbone atoms N, CA, C and O, with a generic
reference conformer, and its MSA column holds no residues but the query's UNK."""

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import jax
import numpy as np

from jfold.featurize.common import msa_profile
from jfold.featurize.residues import Residue, ResidueTable
from jfold.featurize.sites import AtomSites
from jfold.featurize.sites import atom_sites as _atom_sites
from jfold.featurize.system import System
from jfold.featurize.views.protenix import (
    BACKBONE,
    GAP,
    JFOLD_KEYS,
    MOL1_TEMPLATE_AATYPE,
    NUM_CLASSES,
    UNK,
    Layout,
    empty_templates,
    layout,
    mol1_msa,
    residue_features,
    residues,
)

# Role ids from upstream's `STRUCTURAL_TOKEN_ROLES`.
PROTEIN_BB, PROTEIN_SC = 1, 2
# An OpenDDE architecture, as in `jfold.pretrained.recipes.opendde`. The antibody-antigen
# weights are `opendde_v1`, and the design-optimized v2 weights `opendde_v2`.
Architecture = Literal["opendde_v1", "opendde_v2"]
# The empty template slots of each architecture: OpenDDE 2.0 fills all four with gaps, while
# v1 was trained with OpenDDE 1.0's, which are Mol-1's.
TEMPLATE_AATYPE: dict[Architecture, list[int]] = {
    "opendde_v1": MOL1_TEMPLATE_AATYPE,
    "opendde_v2": [GAP] * 4,
}
NO_TWIN = -1
# Upstream divides distance bounds by this, and rejects larger ones.
MAX_DISTANCE = 32.0

# The generic peptide backbone N, CA, C, O of a masked residue, from upstream's
# `target_schema.GENERIC_BACKBONE_REFERENCE`.
GENERIC_BACKBONE = np.array(
    [[-1.458, 0.0, 0.0], [0.0, 0.0, 0.0], [0.551, 1.424, 0.0], [0.014, 2.501, 0.0]], np.float32
)

# A residue as (chain id, residue number from 1), or a whole chain as its id.
Selection = Sequence[str | tuple[str, int]]

STRUCTURAL_KEYS = (
    "structural_token_index", "residue_token_group_id", "subtoken_role", "subtoken_role_id",
    "twin_token_idx", "parent_residue_idx", "atom_to_structural_token_idx",
    "atom_to_structural_tokatom_idx", "structural_distogram_rep_atom_mask",
    "structural_pae_rep_atom_mask", "structural_has_frame", "structural_frame_atom_index",
    "prev_parent_residue_idx", "next_parent_residue_idx", "structural_is_polymer",
    "structural_polymer_type", "structural_seq_pos",
)  # fmt: skip
KEYS = (
    *JFOLD_KEYS, "has_frame", "frame_atom_index", "is_ligand", "pae_rep_atom_mask",
    *STRUCTURAL_KEYS,
)  # fmt: skip


@functools.cache
def table() -> ResidueTable:
    """Return OpenDDE's residue table, with UNK (X) as the masked backbone."""
    masked = Residue(
        atoms=("N", "CA", "C", "O"),
        elements=np.array([7, 6, 6, 8], np.int64),
        charges=np.zeros(4, np.float32),
        conformers=(GENERIC_BACKBONE - GENERIC_BACKBONE.mean(axis=0))[None],
        extra={"ref_mask": np.ones(4, np.int64)},
    )
    return ResidueTable(dict(residues("opendde")) | {"UNK": masked})


def clear_masked(f: dict[str, np.ndarray], masked: np.ndarray) -> dict[str, np.ndarray]:
    """Clear the MSA and template identity at `masked` tokens as
    `sanitize_masked_external_features` does: the MSA's query row holds UNK, every other row
    a gap, the deletions are zero and every template slot holds UNK."""
    if not masked.any():
        return f
    f = dict(f)
    msa = f["msa"].copy()
    msa[:, masked] = GAP
    msa[0, masked] = UNK
    profile = f["profile"].copy()
    profile[masked] = msa_profile(msa[:, masked], NUM_CLASSES, np.float32)
    f["msa"], f["profile"] = msa, profile
    for name in ("has_deletion", "deletion_value", "deletion_mean"):
        f[name] = np.where(masked, 0, f[name]).astype(f[name].dtype)
    f["template_aatype"] = np.where(masked, UNK, f["template_aatype"])
    return f


def structural_tokens(lay: Layout, frame_atom_index: np.ndarray) -> dict[str, np.ndarray]:
    """Split each protein residue into a backbone and a side-chain token as
    `tokenize_structural` does, keeping a residue with no side-chain atoms (glycine or a
    masked residue) whole."""
    num_atoms = len(lay.names)
    parent, role, twin = [], [], []
    atom_token = np.zeros(num_atoms, np.int64)
    atom_position = np.zeros(num_atoms, np.int64)
    centre = np.zeros(num_atoms, np.int64)
    for t in range(lay.num_tokens):
        atoms = range(lay.atom_start[t], lay.atom_start[t + 1])
        side_chain = [i for i in atoms if lay.names[i] not in BACKBONE]
        if not side_chain:
            groups = [(PROTEIN_BB, list(atoms), ("CA", "N", "C"))]
        else:
            groups = [
                (PROTEIN_BB, [i for i in atoms if lay.names[i] in BACKBONE], ("CA", "N", "C")),
                (PROTEIN_SC, side_chain, ("CB",)),
            ]
        first = len(parent)
        for r, members, centres in groups:
            index = len(parent)
            parent.append(t)
            role.append(r)
            twin.append(NO_TWIN if len(groups) == 1 else 2 * first + 1 - index)
            atom_token[members] = index
            atom_position[members] = np.arange(len(members))
            names = [lay.names[i] for i in members]
            centre[members[next((names.index(c) for c in centres if c in names), 0)]] = 1
    parent = np.array(parent, np.int64)
    role = np.array(role, np.int64)
    num = len(parent)
    residue = np.arange(lay.num_tokens)
    same_as_prev = np.concatenate([[False], lay.chain[1:] == lay.chain[:-1]])
    same_as_next = np.concatenate([lay.chain[:-1] == lay.chain[1:], [False]])
    return {
        "structural_token_index": np.arange(num, dtype=np.int64),
        "residue_token_group_id": parent,
        "subtoken_role": role,
        "subtoken_role_id": role.copy(),
        "twin_token_idx": np.array(twin, np.int64),
        "parent_residue_idx": parent.copy(),
        "atom_to_structural_token_idx": atom_token,
        "atom_to_structural_tokatom_idx": atom_position,
        "structural_distogram_rep_atom_mask": centre,
        "structural_pae_rep_atom_mask": centre.copy(),
        "structural_has_frame": np.ones(num, np.int64),
        "structural_frame_atom_index": frame_atom_index[parent],
        "prev_parent_residue_idx": np.where(same_as_prev, residue - 1, -1)[parent],
        "next_parent_residue_idx": np.where(same_as_next, residue + 1, -1)[parent],
        "structural_is_polymer": np.ones(num, np.int64),
        "structural_polymer_type": np.ones(num, np.int64),  # protein
        "structural_seq_pos": lay.res_id[parent],
    }


@dataclass(frozen=True)
class PairDistance:
    """Bound the distance between every residue of `left` and every residue of `right`, in
    Å between representative atoms (CA for proteins)."""

    left: Selection
    right: Selection
    max_distance: float
    min_distance: float = 0.0


@dataclass(frozen=True)
class SiteDistance:
    """Ask that each `site` residue lie within `max_distance` Å of its nearest `source`
    residue."""

    source: Selection
    site: Selection
    max_distance: float


@dataclass(frozen=True)
class DistanceConstraints:
    """`opendde_v2`'s conditioning, as in an upstream job's `distance_constraint`. The model
    is guided towards these, not forced to satisfy them."""

    pair: Sequence[PairDistance] = ()
    site: Sequence[SiteDistance] = ()


def _bound(value: float, name: str, *, allow_zero: bool) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        kind = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {kind}, got {value}")
    if value > MAX_DISTANCE:
        raise ValueError(f"{name} must be at most {MAX_DISTANCE} Å, got {value}")
    return value


def distance_constraint(system: System, constraints: DistanceConstraints) -> np.ndarray:
    """Return the `[T, T, 5]` tensor upstream's `build_distance_constraint_tensor` builds.

    Its channels are pair present, pair minimum, pair maximum, site present and site
    maximum, with distances divided by `MAX_DISTANCE`. Site entries have source residues in
    rows and site residues in columns."""
    tokens, chains = {}, {}
    for chain in system.chains:
        start = len(tokens)
        for number in range(1, len(chain.sequence) + 1):
            tokens[(chain.id, number)] = len(tokens)
        chains[chain.id] = range(start, len(tokens))

    def select(selection: Selection, name: str) -> list[int]:
        out = set()
        for item in selection:
            if isinstance(item, str):
                if item not in chains:
                    raise ValueError(f"{name}: chain {item!r} is not in the system")
                out.update(chains[item])
            else:
                residue = (item[0], int(item[1]))
                if residue not in tokens:
                    raise ValueError(f"{name}: residue {residue} is not in the system")
                out.add(tokens[residue])
        if not out:
            raise ValueError(f"{name} selects no residues")
        return sorted(out)

    f = np.zeros((len(tokens), len(tokens), 5), np.float32)
    bounds: dict[tuple[int, int], tuple[float, float]] = {}
    for n, c in enumerate(constraints.pair):
        lo = _bound(c.min_distance, f"pair[{n}].min_distance", allow_zero=True)
        hi = _bound(c.max_distance, f"pair[{n}].max_distance", allow_zero=False)
        if lo > hi:
            raise ValueError(f"pair[{n}]: min_distance {lo} exceeds max_distance {hi}")
        for i in select(c.left, f"pair[{n}].left"):
            for j in select(c.right, f"pair[{n}].right"):
                if i == j:
                    raise ValueError(f"pair[{n}] bounds a residue's distance to itself")
                for key in ((i, j), (j, i)):
                    old_lo, old_hi = bounds.get(key, (0.0, MAX_DISTANCE))
                    new = (max(old_lo, lo), min(old_hi, hi))
                    if new[0] > new[1]:
                        raise ValueError(f"pair constraints on tokens {key} do not intersect")
                    bounds[key] = new
    for (i, j), (lo, hi) in bounds.items():
        f[i, j, :3] = 1.0, lo / MAX_DISTANCE, hi / MAX_DISTANCE
    claimed: set[int] = set()
    for n, c in enumerate(constraints.site):
        hi = _bound(c.max_distance, f"site[{n}].max_distance", allow_zero=False)
        source = select(c.source, f"site[{n}].source")
        site = select(c.site, f"site[{n}].site")
        if set(source) & set(site):
            raise ValueError(f"site[{n}]: source and site share residues")
        if claimed & set(site):
            raise ValueError(f"site[{n}]: a site residue belongs to an earlier site constraint")
        claimed.update(site)
        f[np.ix_(source, site, [3, 4])] = 1.0, hi / MAX_DISTANCE
    return f


def features(
    system: System,
    *,
    architecture: Architecture,
    key: jax.Array | None = None,
    use_msa: bool | None = None,
    constraints: DistanceConstraints | None = None,
) -> dict[str, np.ndarray]:
    """Return OpenDDE's feature dict, randomly rotating then translating each reference
    conformer if `key` is given. With `constraints`, the dict also holds
    `distance_constraint`, which only `opendde_v2` takes.

    `architecture` is the weights' architecture. It sets the empty template slots, which
    change the trunk, so features for one architecture do not suit the other."""
    if architecture not in TEMPLATE_AATYPE:
        raise ValueError(f"unknown OpenDDE architecture {architecture!r}")
    system = system.without_templates("OpenDDE")
    if use_msa is None:
        use_msa = any(c.msa is not None for c in system.chains)
    lay = layout(system, table())
    f = residue_features(system, lay, key, translate_first=False)
    f |= mol1_msa(system, use_msa)
    f |= empty_templates(lay.num_tokens, TEMPLATE_AATYPE[architecture])
    f = clear_masked(f, np.array([c == "X" for c in lay.sequence]))
    f |= structural_tokens(lay, f["frame_atom_index"])
    out = {k: f[k] for k in KEYS}
    if constraints is not None:
        out["distance_constraint"] = distance_constraint(system, constraints)
    return out


def atom_sites(system: System) -> AtomSites:
    """Describe each real atom of `features(system)`, with `token` indexing residues rather
    than structural tokens."""
    return _atom_sites(system.chains, table(), oxt=True)
