"""Hopper (SM90) and Blackwell (SM100) Pallas Mosaic GPU & Triton fused kernels with pure-JAX fallbacks."""

from jfold.kernels.common import LOG2E, is_blackwell, is_hopper, is_mosaic_gpu
from jfold.kernels.diffusion_attn import (
    can_use_local_window_attn,
    can_use_qkvg_attn,
    fused_qkvg_attention,
    local_window_attention,
    qkvg_seq_align,
)
from jfold.kernels.fp8 import (
    can_use_triton_layer_norm,
    fp8_matmul,
    layer_norm_fp8,
    quantize_fp8_channel,
)
from jfold.kernels.gated import (
    can_use_gated,
    can_use_gated_fp8,
    gated_projection,
    gated_projection_fp8,
)
from jfold.kernels.tri_attn import can_use_tri_attn_qkvg, triangle_attention_qkvg

__all__ = [
    "LOG2E",
    "can_use_gated",
    "can_use_gated_fp8",
    "can_use_local_window_attn",
    "can_use_qkvg_attn",
    "can_use_tri_attn_qkvg",
    "can_use_triton_layer_norm",
    "fp8_matmul",
    "fused_qkvg_attention",
    "gated_projection",
    "gated_projection_fp8",
    "is_blackwell",
    "is_hopper",
    "is_mosaic_gpu",
    "layer_norm_fp8",
    "local_window_attention",
    "qkvg_seq_align",
    "quantize_fp8_channel",
    "triangle_attention_qkvg",
]
