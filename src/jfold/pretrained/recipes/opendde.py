"""OpenDDE v1 (`opendde_v1` and the antibody-antigen weights `opendde_abag.pt`) and v2
(`opendde_v2` and the design-optimized weights `opendde_v2_co.pt`), built as `opendde`'s
inference runner does.

The v2 weights are under the OpenDDE-v2 Community License, not Apache-2.0 like v1. It
allows free internal use, including commercial drug development, but providing the model
as a service to outside parties needs a written agreement with Aureka. See
`LICENSE-OpenDDE-v2.md`, which is saved with each converted v2 model."""

from pathlib import Path

import equinox as eqx

from jfold.pretrained import Release
from jfold.pretrained.recipes.protenix import load_state

V2_LICENSE = Path(__file__).with_name("LICENSE-OpenDDE-v2.md")


def configs(architecture: str):
    """Return the inference config for `architecture` (`opendde_v1` or `opendde_v2`), in fp32
    and with plain-PyTorch kernels for the converter."""
    from opendde.config.inference import build_inference_config

    configs = build_inference_config(model_name=architecture, fill_required_with_null=True)
    configs.dtype = "fp32"
    configs.triangle_multiplicative = configs.triangle_attention = "torch"
    configs.enable_diffusion_shared_vars_cache = False
    configs.enable_efficient_fusion = False
    return configs


def _fetch(architecture: str, filename: str):
    def fetch(directory: Path) -> None:
        from opendde.config.model_manifest import checkpoint_url
        from opendde.utils.download import download_from_url

        url = checkpoint_url(filename, model_name=architecture)
        download_from_url(url, str(directory / filename))

    return fetch


def _build(architecture: str):
    def build(checkpoint: Path):
        from opendde.model.opendde import OpenDDE

        cfg = configs(architecture)
        return load_state(OpenDDE(cfg), checkpoint, strict=cfg.load_strict)

    return build


def _convert(model) -> eqx.Module:
    from jfold.convert import opendde

    return opendde.structure_model(model)


def _license(architecture: str, filename: str) -> str | None:
    if architecture != "opendde_v2":
        return None
    return (
        f"Converted to JAX by jfold from OpenDDE {architecture} ({filename}, opendde 2.0.0). "
        "The weights are unchanged apart from their format.\n\n" + V2_LICENSE.read_text()
    )


def _release(architecture: str, filename: str) -> Release:
    return Release(
        upstream="opendde",
        source=(
            "opendde.config.model_manifest.checkpoint_url"
            f"({filename!r}, model_name={architecture!r})"
        ),
        filename=filename,
        fetch=_fetch(architecture, filename),
        build=_build(architecture),
        convert=_convert,
        license=_license(architecture, filename),
    )


RELEASES = {
    "opendde_v1": _release("opendde_v1", "opendde.pt"),
    "opendde_abag": _release("opendde_v1", "opendde_abag.pt"),
    "opendde_v2": _release("opendde_v2", "opendde_v2.pt"),
    "opendde_v2_co": _release("opendde_v2", "opendde_v2_co.pt"),
}
