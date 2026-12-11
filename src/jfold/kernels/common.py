"""Shared Hopper (SM90) Pallas Mosaic GPU / Triton capability checks and constants."""

import functools
import math

import jax
from jax.extend import backend

try:
    import jax.experimental.pallas as pl
    import jax.experimental.pallas.mosaic_gpu as plgpu

    HAS_MOSAIC_GPU = True
except ImportError:  # pragma: no cover - older JAX or CPU-only builds
    pl = None
    plgpu = None
    HAS_MOSAIC_GPU = False

try:
    import jax.experimental.pallas.triton as pltriton

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    pltriton = None
    HAS_TRITON = False

LOG2E = math.log2(math.e)
E4M3_MAX = 448.0


@functools.lru_cache(maxsize=1)
def is_hopper() -> bool:
    """Return True if the default device is an NVIDIA Hopper (SM90) GPU with Mosaic GPU."""
    if not HAS_MOSAIC_GPU or jax.default_backend() != "gpu":
        return False
    try:
        device = backend.get_default_device()
        return getattr(device, "compute_capability", None) == "9.0"
    except RuntimeError:
        return False


def num_sms() -> int:
    if abstract_device := jax.sharding.get_abstract_mesh().abstract_device:
        return abstract_device.num_cores
    return backend.get_default_device().core_count
