"""Shared helpers for model featurization views."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from jfold.featurize.system import THREE_LETTER

# Boltz-1 / Boltz-2 / ProMERA / BioEmu2 / ESMFold2 residue token indices.
BOLTZ_GAP, BOLTZ_UNK = 1, 22
_BOLTZ_AMINO_ACIDS = sorted(name for name in THREE_LETTER.values() if name != "UNK")
BOLTZ_TOKEN: dict[str, int] = {
    k: 2 + _BOLTZ_AMINO_ACIDS.index(v) for k, v in THREE_LETTER.items() if k != "X"
} | {"X": BOLTZ_UNK}


def atom_name_chars(names: Sequence[str]) -> np.ndarray:
    """Encode atom names as `[N, 4]` ASCII offsets (`ord(c) - 32`, space-padded to 4)."""
    return np.array([[ord(c) - 32 for c in n.ljust(4)[:4]] for n in names], np.int64)


def msa_profile(msa: np.ndarray, num_classes: int, dtype=np.float64) -> np.ndarray:
    """Return per-column class frequencies `[T, num_classes]` for `[S, T]` integer classes
    without materializing an `[S, T, num_classes]` one-hot array."""
    num_rows, num_cols = msa.shape
    offsets = np.arange(num_cols, dtype=np.int64) * num_classes
    counts = np.bincount(
        (np.asarray(msa, np.int64) + offsets[None, :]).ravel(),
        minlength=num_cols * num_classes,
    ).reshape(num_cols, num_classes)
    return counts.astype(dtype) / dtype(num_rows)


def quaternion_to_matrix(q, *, scalar_first: bool = True):
    """Convert quaternions `[..., 4]` to 3×3 rotation matrices `[..., 3, 3]`, working on
    both NumPy and JAX arrays."""
    xp = jnp if isinstance(q, jax.Array) else np
    q = xp.asarray(q)
    if scalar_first:
        r, i, j, k = xp.moveaxis(q, -1, 0)
    else:
        i, j, k, r = xp.moveaxis(q, -1, 0)
    two_s = 2.0 / xp.sum(q * q, axis=-1)
    return xp.stack(
        [
            xp.stack(
                [
                    1 - two_s * (j * j + k * k),
                    two_s * (i * j - k * r),
                    two_s * (i * k + j * r),
                ],
                axis=-1,
            ),
            xp.stack(
                [
                    two_s * (i * j + k * r),
                    1 - two_s * (i * i + k * k),
                    two_s * (j * k - i * r),
                ],
                axis=-1,
            ),
            xp.stack(
                [
                    two_s * (i * k - j * r),
                    two_s * (j * k + i * r),
                    1 - two_s * (i * i + j * j),
                ],
                axis=-1,
            ),
        ],
        axis=-2,
    )
