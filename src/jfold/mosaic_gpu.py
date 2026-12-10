"""Hopper (SM90) Pallas Mosaic GPU fused kernels with automatic pure-JAX fallback.

Provides a fused TMA + WGMMA dual-projection gating kernel (`gated_projection`) used by
`Transition` (`silu(x @ Wa.T) * (x @ Wb.T)`), `SwiGLU`, and `TriangleMultiplication`
(`(xa @ Wa.T) * sigmoid(xb @ Wb.T) * mask`). On non-Hopper devices, non-bfloat16 dtypes,
small inputs, or unaligned channel widths, it falls back seamlessly to pure JAX.
"""

import functools
import math
from typing import Literal

import jax
import jax.numpy as jnp
from jax import lax
from jax.extend import backend
from jaxtyping import Array, Bool, Float

try:
    import jax.experimental.pallas as pl
    import jax.experimental.pallas.mosaic_gpu as plgpu

    _HAS_MOSAIC_GPU = True
except ImportError:  # pragma: no cover - older JAX or CPU-only builds
    pl = None
    plgpu = None
    _HAS_MOSAIC_GPU = False

try:
    import jax.experimental.pallas.triton as pltriton

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    pltriton = None
    _HAS_TRITON = False

_MIN_ROWS = 4096  # Below this, XLA/cuBLAS beats launching persistent Hopper CTAs.
_TILE_M = 64  # Per compute warpgroup; 2 compute warpgroups -> 128 rows per CTA.
_CTA_TILE_M = _TILE_M * 2
_TILE_K = 64
_MIN_K = 128  # Warp-specialized pipeline requires k_iters >= 2.


@functools.lru_cache(maxsize=1)
def is_supported() -> bool:
    """Return True if the default device is an NVIDIA Hopper (SM90) GPU with Mosaic GPU."""
    if not _HAS_MOSAIC_GPU or jax.default_backend() != "gpu":
        return False
    try:
        device = backend.get_default_device()
        return getattr(device, "compute_capability", None) == "9.0"
    except RuntimeError:
        return False


def _num_sms() -> int:
    if abstract_device := jax.sharding.get_abstract_mesh().abstract_device:
        return abstract_device.num_cores
    return backend.get_default_device().core_count


def _ref_gated_2d(
    xa: Float[Array, "M K"],
    wa: Float[Array, "N K"],
    wb: Float[Array, "N K"],
    xb: Float[Array, "M K"] | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
) -> Float[Array, "M N"] | Float[Array, "N M"]:
    dtype = xa.dtype
    xb_eff = xa if xb is None else xb
    a = jnp.einsum("mk,nk->mn", xa, wa.astype(dtype), preferred_element_type=jnp.float32)
    b = jnp.einsum("mk,nk->mn", xb_eff, wb.astype(dtype), preferred_element_type=jnp.float32)
    if ba is not None:
        a = a + ba
    if bb is not None:
        b = b + bb
    a, b = a.astype(dtype), b.astype(dtype)
    out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
    if mask is not None:
        out = out * mask[:, None].astype(out.dtype)
    if residual is not None:
        out = residual + out
    return out.T if channel_major else out


def _launch_mgpu_gated_2d(
    xa: Float[Array, "M K"],
    wa: Float[Array, "N K"],
    wb: Float[Array, "N K"],
    xb: Float[Array, "M K"] | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
) -> Float[Array, "M N"] | Float[Array, "N M"]:
    m, k = xa.shape
    n, _ = wa.shape
    dtype = xa.dtype
    wa = wa.astype(dtype)
    wb = wb.astype(dtype)
    ba_f32 = None if ba is None else ba.astype(jnp.float32)
    bb_f32 = None if bb is None else bb.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)

    m_pad = -m % _CTA_TILE_M
    if m_pad:
        xa = jnp.pad(xa, [(0, m_pad), (0, 0)])
        if xb is not None:
            xb = jnp.pad(xb, [(0, m_pad), (0, 0)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if residual is not None:
            residual = jnp.pad(residual, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad

    tile_n = 128 if (n % 128 == 0 and n >= 512) else 64
    dual_in = xb is not None
    m_iters = m_padded // _CTA_TILE_M
    n_iters = n // tile_n
    k_iters = k // _TILE_K
    # Dual-input loads 4 SMEM tiles per stage instead of 3, so cap stages to stay under 228 KB,
    # and never exceed k_iters.
    max_concurrent_steps = min(2 if dual_in else 3, k_iters)

    swizzle = plgpu.find_swizzle(_TILE_K * jnp.dtype(dtype).itemsize * 8)
    swizzle_elems = swizzle // jnp.dtype(dtype).itemsize
    transforms = (plgpu.TilingTransform((8, swizzle_elems)), plgpu.SwizzleTransform(swizzle))

    epi_tile_m = _TILE_M
    epi_tile_n = min(64, tile_n)
    num_out_slots = tile_n // epi_tile_n
    out_minor = epi_tile_m if channel_major else epi_tile_n
    out_swizzle = plgpu.find_swizzle(out_minor * jnp.dtype(dtype).itemsize * 8)
    out_swizzle_elems = out_swizzle // jnp.dtype(dtype).itemsize
    out_transforms = (
        plgpu.TilingTransform((8, out_swizzle_elems)),
        plgpu.SwizzleTransform(out_swizzle),
    )
    out_smem_shape = (
        (2, num_out_slots, epi_tile_n, epi_tile_m)
        if channel_major
        else (2, num_out_slots, epi_tile_m, epi_tile_n)
    )
    out_shape = (n, m_padded) if channel_major else (m_padded, n)

    def kernel_body(
        xa_gmem, wa_gmem, wb_gmem, xb_gmem, ba_gmem, bb_gmem, mask_gmem, res_gmem, out_gmem
    ):
        in_specs = [
            plgpu.BlockSpec(
                (_CTA_TILE_M, _TILE_K), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
            plgpu.BlockSpec(
                (tile_n, _TILE_K), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
            plgpu.BlockSpec(
                (tile_n, _TILE_K), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
        ]
        if dual_in:
            in_specs.append(
                plgpu.BlockSpec(
                    (_CTA_TILE_M, _TILE_K),
                    lambda ki: (0, ki),
                    transforms=transforms,
                    memory_space=plgpu.SMEM,
                )
            )

        def get_pipeline(pipeline_body, compute_context):
            return plgpu.emit_pipeline_warp_specialized(
                pipeline_body,
                grid=(k_iters,),
                memory_registers=40,
                in_specs=in_specs,
                wg_axis="wg",
                num_compute_wgs=2,
                max_concurrent_steps=max_concurrent_steps,
                compute_context=compute_context,
            )

        ignore = lambda *_, **__: None
        alloc_args = (xa_gmem, wa_gmem, wb_gmem, xb_gmem) if dual_in else (xa_gmem, wa_gmem, wb_gmem)

        @functools.partial(
            pl.run_scoped,
            pipeline_allocs=get_pipeline(ignore, ignore).get_allocations(*alloc_args),
            out_smem=plgpu.SMEM(out_smem_shape, dtype, transforms=out_transforms),
            res_barrier=(
                None if res_gmem is None else plgpu.Barrier(num_barriers=2 * num_out_slots)
            ),
            collective_axes="wg",
        )
        def _scope(pipeline_allocs, out_smem, res_barrier):
            wg_idx = lax.axis_index("wg")
            wg_m_slice = pl.ds(wg_idx * _TILE_M, _TILE_M)

            @plgpu.nd_loop((m_iters * n_iters,), collective_axes="grid")
            def _mn_loop(loop_info: plgpu.NDLoopInfo):
                (lin_idx,) = loop_info.index
                m_idx, n_idx = plgpu.planar_snake(lin_idx, (m_iters, n_iters), 1, 8)
                cta_m_slice = pl.ds(m_idx * _CTA_TILE_M, _CTA_TILE_M)
                cta_n_slice = pl.ds(n_idx * tile_n, tile_n)
                wg_m_global = pl.ds(m_idx * _CTA_TILE_M + wg_idx * _TILE_M, _TILE_M)

                def compute_context(eval_pipeline):
                    @functools.partial(
                        pl.run_scoped,
                        acc_a=plgpu.ACC((_TILE_M, tile_n), jnp.float32),
                        acc_b=plgpu.ACC((_TILE_M, tile_n), jnp.float32),
                    )
                    def _acc_scope(acc_a, acc_b):
                        eval_pipeline((acc_a, acc_b))
                        a = acc_a[...]
                        b = acc_b[...]
                        # Prefetch residual tiles into out_smem while computing gating in registers.
                        if res_gmem is not None:
                            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                plgpu.copy_gmem_to_smem(
                                    res_gmem.at[cta_m_slice, cta_n_slice].at[
                                        wg_m_slice, epi_n_slice
                                    ],
                                    out_smem.at[wg_idx, epi_ni],
                                    res_barrier.at[wg_idx * num_out_slots + epi_ni],
                                )
                        if ba_gmem is not None:
                            ba_v = plgpu.load(
                                ba_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            a = a + lax.broadcast_in_dim(ba_v, (_TILE_M, tile_n), (1,))
                        if bb_gmem is not None:
                            bb_v = plgpu.load(
                                bb_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            b = b + lax.broadcast_in_dim(bb_v, (_TILE_M, tile_n), (1,))
                        out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
                        if mask_gmem is not None:
                            mv = plgpu.load(
                                mask_gmem.at[wg_m_global], layout=plgpu.Layout.WGMMA.reduce((1,))
                            )
                            out = out * lax.broadcast_in_dim(mv, (_TILE_M, tile_n), (0,))

                        if res_gmem is None:
                            out = out.astype(dtype)
                            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                if channel_major:
                                    out_smem.at[wg_idx, epi_ni].T[...] = out[:, epi_n_slice]
                                    plgpu.commit_smem()
                                    plgpu.copy_smem_to_gmem(
                                        out_smem.at[wg_idx, epi_ni],
                                        out_gmem.at[cta_n_slice, cta_m_slice].at[
                                            epi_n_slice, wg_m_slice
                                        ],
                                    )
                                else:
                                    out_smem[wg_idx, epi_ni] = out[:, epi_n_slice]
                                    plgpu.commit_smem()
                                    plgpu.copy_smem_to_gmem(
                                        out_smem.at[wg_idx, epi_ni],
                                        out_gmem.at[cta_m_slice, cta_n_slice].at[
                                            wg_m_slice, epi_n_slice
                                        ],
                                    )
                        else:
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                plgpu.barrier_wait(res_barrier.at[wg_idx * num_out_slots + epi_ni])
                                res_val = out_smem[wg_idx, epi_ni].astype(jnp.float32)
                                out_smem[wg_idx, epi_ni] = (res_val + out[:, epi_n_slice]).astype(
                                    dtype
                                )
                                plgpu.commit_smem()
                                plgpu.copy_smem_to_gmem(
                                    out_smem.at[wg_idx, epi_ni],
                                    out_gmem.at[cta_m_slice, cta_n_slice].at[
                                        wg_m_slice, epi_n_slice
                                    ],
                                )

                if dual_in:

                    def mma_body(idxs, xa_smem, wa_smem, wb_smem, xb_smem, accs):
                        acc_a, acc_b = accs
                        plgpu.wgmma(acc_a, xa_smem.at[wg_m_slice], wa_smem.T)
                        plgpu.wgmma(acc_b, xb_smem.at[wg_m_slice], wb_smem.T)
                        plgpu.wgmma_wait(0)
                        return acc_a, acc_b

                    get_pipeline(mma_body, compute_context)(
                        xa_gmem.at[cta_m_slice, :],
                        wa_gmem.at[cta_n_slice, :],
                        wb_gmem.at[cta_n_slice, :],
                        xb_gmem.at[cta_m_slice, :],
                        allocations=pipeline_allocs,
                    )
                else:

                    def mma_body(idxs, xa_smem, wa_smem, wb_smem, accs):
                        acc_a, acc_b = accs
                        plgpu.wgmma(acc_a, xa_smem.at[wg_m_slice], wa_smem.T)
                        plgpu.wgmma(acc_b, xa_smem.at[wg_m_slice], wb_smem.T)
                        plgpu.wgmma_wait(0)
                        return acc_a, acc_b

                    get_pipeline(mma_body, compute_context)(
                        xa_gmem.at[cta_m_slice, :],
                        wa_gmem.at[cta_n_slice, :],
                        wb_gmem.at[cta_n_slice, :],
                        allocations=pipeline_allocs,
                    )

        plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    f = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct(out_shape, dtype),
        grid=(_num_sms(),),
        grid_names=("grid",),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
    )
    out = f(xa, wa, wb, xb, ba_f32, bb_f32, mask_f32, residual)
    if m_pad:
        return out[:, :m] if channel_major else out[:m]
    return out


def _make_vmap_and_vjp(mode: Literal["silu", "sigmoid"], channel_major: bool):
    @jax.custom_batching.custom_vmap
    def primal(xa, wa, wb, xb, ba, bb, mask, residual):
        return _launch_mgpu_gated_2d(
            xa, wa, wb, xb, ba, bb, mask, residual, mode=mode, channel_major=channel_major
        )

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, xa, wa, wb, xb, ba, bb, mask, residual):
        b_xa, b_wa, b_wb, b_xb, b_ba, b_bb, b_mask, b_res = in_batched
        if not (b_wa or b_wb or b_ba or b_bb):
            # Shared weights across the batch axis: flatten leading axis into M for one kernel call.
            bcast = lambda arr, batched: (
                None
                if arr is None
                else (arr if batched else jnp.broadcast_to(arr, (axis_size, *arr.shape)))
            )
            xa_b = bcast(xa, b_xa)
            xb_b = bcast(xb, b_xb)
            mask_b = bcast(mask, b_mask)
            res_b = bcast(residual, b_res)
            m = xa_b.shape[1]
            out = primal(
                xa_b.reshape(axis_size * m, xa_b.shape[2]),
                wa,
                wb,
                None if xb_b is None else xb_b.reshape(axis_size * m, xb_b.shape[2]),
                ba,
                bb,
                None if mask_b is None else mask_b.reshape(axis_size * m),
                None if res_b is None else res_b.reshape(axis_size * m, res_b.shape[2]),
            )
            if channel_major:
                return jnp.moveaxis(out.reshape(-1, axis_size, m), 1, 0), True
            return out.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(
                functools.partial(_ref_gated_2d, mode=mode, channel_major=channel_major),
                in_axes=in_axes,
            )(xa, wa, wb, xb, ba, bb, mask, residual),
            True,
        )

    @jax.custom_vjp
    def wrapped(xa, wa, wb, xb, ba, bb, mask, residual):
        return primal(xa, wa, wb, xb, ba, bb, mask, residual)

    def fwd(xa, wa, wb, xb, ba, bb, mask, residual):
        return primal(xa, wa, wb, xb, ba, bb, mask, residual), (
            xa,
            wa,
            wb,
            xb,
            ba,
            bb,
            mask,
            residual,
        )

    def bwd(res, g):
        _, vjp_fn = jax.vjp(
            functools.partial(_ref_gated_2d, mode=mode, channel_major=channel_major), *res
        )
        return vjp_fn(g)

    wrapped.defvjp(fwd, bwd)
    return wrapped


_MGPU_OPS = {
    ("silu", False): _make_vmap_and_vjp("silu", False),
    ("silu", True): _make_vmap_and_vjp("silu", True),
    ("sigmoid", False): _make_vmap_and_vjp("sigmoid", False),
    ("sigmoid", True): _make_vmap_and_vjp("sigmoid", True),
}


def can_use_mgpu(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array | None = None,
    residual: Array | None = None,
    *,
    channel_major: bool = False,
) -> bool:
    """Return True if the Hopper Mosaic GPU kernel can handle these shapes on this device."""
    if not is_supported():
        return False
    if channel_major and residual is not None:
        return False
    if xa.dtype != jnp.bfloat16 or (xb is not None and xb.dtype != jnp.bfloat16):
        return False
    if xb is not None and xb.shape != xa.shape:
        return False
    k = xa.shape[-1]
    n = wa.shape[-2]
    m = xa.size // k
    if residual is not None and (residual.dtype != xa.dtype or residual.shape != (*xa.shape[:-1], n)):
        return False
    return (
        m >= _MIN_ROWS
        and k >= _MIN_K
        and k % _TILE_K == 0
        and n >= 64
        and n % 64 == 0
        and wa.shape == (n, k)
        and wb.shape == (n, k)
    )


def gated_projection(
    xa: Float[Array, "... K"],
    wa: Float[Array, "N K"],
    wb: Float[Array, "N K"],
    *,
    xb: Float[Array, "... K"] | None = None,
    ba: Float[Array, " N"] | None = None,
    bb: Float[Array, " N"] | None = None,
    mask: Bool[Array, " ..."] | Float[Array, " ..."] | None = None,
    residual: Float[Array, "... N"] | None = None,
    mode: Literal["silu", "sigmoid"] = "silu",
    channel_major: bool = False,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "... N"] | Float[Array, "N ..."]:
    """Compute fused gated projection with Mosaic GPU on Hopper (SM90) and pure-JAX fallback.

    - `mode="silu"`: `silu(xa @ wa.T + ba) * (xb @ wb.T + bb)` (with `xb = xa` if None)
    - `mode="sigmoid"`: `(xa @ wa.T + ba) * sigmoid(xb @ wb.T + bb)` (with `xb = xa` if None)
    Multiplies by `mask[..., None]` when `mask` is provided, adds `residual` if provided, and
    returns shape `(N, *lead)` when `channel_major=True` (avoiding a separate transpose).
    """
    lead = xa.shape[:-1]
    k = xa.shape[-1]
    n = wa.shape[-2]
    m = xa.size // k
    xa_2d = xa.reshape(m, k)
    xb_2d = None if xb is None else xb.reshape(m, xb.shape[-1])
    mask_1d = None if mask is None else mask.reshape(m)
    res_2d = None if residual is None else residual.reshape(m, n)
    if use_mosaic_gpu and can_use_mgpu(
        xa_2d, wa, wb, xb_2d, res_2d, channel_major=channel_major
    ):
        out = _MGPU_OPS[(mode, channel_major)](xa_2d, wa, wb, xb_2d, ba, bb, mask_1d, res_2d)
    else:
        out = _ref_gated_2d(
            xa_2d, wa, wb, xb_2d, ba, bb, mask_1d, res_2d, mode=mode, channel_major=channel_major
        )
    return out.reshape(n, *lead) if channel_major else out.reshape(*lead, n)


# ---------------------------------------------------------------------------
# Hopper (SM90) Mosaic GPU TriangleAttention (fused shared pair bias + gate)
# ---------------------------------------------------------------------------

_LOG2E = math.log2(math.e)
_TRI_ATTN_SEQ_ALIGN = 128


def _ref_tri_attn(
    q: Float[Array, "A B H D"],
    k: Float[Array, "A B H D"],
    v: Float[Array, "A B H D"],
    g: Float[Array, "A B H D"],
    bias: Float[Array, "H T T"],
    *,
    col_mode: bool = False,
) -> Float[Array, "A B H D"]:
    if col_mode:
        q, k, v, g = (jnp.swapaxes(x, 0, 1) for x in (q, k, v, g))
    seq_len = q.shape[1]
    if seq_len % 16 == 0 and q.shape[-1] % 8 == 0 and q.shape[-1] <= 128:
        from jfold.blocks.pairformer import _cudnn_attention

        o = _cudnn_attention(q, k, v, bias[None])
    else:
        o = jax.nn.dot_product_attention(q, k, v, bias=bias[None])
    o = o * jax.nn.sigmoid(g).astype(o.dtype)
    return jnp.swapaxes(o, 0, 1) if col_mode else o


def _launch_tri_attn_pinned(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    bias_l2: jax.Array,
    *,
    col_mode: bool,
    rows_per_cta: int,
) -> jax.Array:
    """Pinned-bias Mosaic GPU TriangleAttention for T in {128, 256, 384, 512}.

    Pins each CTA's `[cta_q, T]` head bias in SMEM across `rows_per_cta` rows, runs 4 compute
    warpgroups for T=256 (1 q_tile -> K/V loaded once per row) or 2 compute warpgroups for
    T in {128, 384, 512}, and double-buffers Q, G, K, V in the memory warpgroup.
    """
    if col_mode:
        seq_len, rows, num_heads, head_dim = q.shape
    else:
        rows, seq_len, num_heads, head_dim = q.shape
    dtype = q.dtype
    block_q = 64
    block_kv = 64
    num_compute_wgs = 4 if seq_len == 256 else 2
    cta_q = num_compute_wgs * block_q
    num_q_tiles = seq_len // cta_q
    kv_steps = seq_len // block_kv
    stages = 2
    num_rg = rows // rows_per_cta
    scale_log2e = (head_dim**-0.5) * _LOG2E

    d_swizzle = plgpu.find_swizzle(head_dim * jnp.dtype(dtype).itemsize * 8)
    d_transforms = (
        plgpu.TilingTransform((8, d_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(d_swizzle),
    )
    b_swizzle = plgpu.find_swizzle(block_kv * jnp.dtype(dtype).itemsize * 8)
    b_transforms = (
        plgpu.TilingTransform((8, b_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(b_swizzle),
    )

    def srow(ref, r_idx, seq_s, h_idx):
        return ref.at[seq_s, r_idx, h_idx] if col_mode else ref.at[r_idx, seq_s, h_idx]

    def kernel(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref, scoped):
        head = lax.axis_index("head")
        q_tile = lax.axis_index("q_tile")
        rg = lax.axis_index("row_group")
        wg_idx = lax.axis_index("wg")

        q_smem, o_smem, g_smem, k_smem, v_smem, b_smem = scoped[0]
        k_bar, v_bar, b_bar, q_bar, g_bar, k_cons, v_cons, q_cons, g_cons = scoped[1]
        row_base = rg * rows_per_cta
        q_base0 = q_tile * cta_q

        @pl.when(wg_idx < num_compute_wgs)
        def _compute():
            q_seq_base = q_base0 + wg_idx * block_q
            plgpu.barrier_wait(b_bar.at[0])

            def row_loop(ri, _):
                row = row_base + ri
                rslot = lax.rem(ri, jnp.array(2, ri.dtype))
                plgpu.barrier_wait(q_bar.at[rslot])
                q_cur = q_smem.at[rslot, wg_idx]

                m_i = plgpu.layout_cast(
                    jnp.full((block_q,), -jnp.inf, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
                )
                l_i = plgpu.layout_cast(
                    jnp.full((block_q,), 0.0, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
                )
                acc = plgpu.layout_cast(
                    jnp.full((block_q, head_dim), 0.0, jnp.float32), plgpu.Layout.WGMMA
                )

                step0 = ri * kv_steps
                plgpu.barrier_wait(k_bar.at[lax.rem(step0, jnp.array(stages, step0.dtype))])

                def kv_loop(kv_step, carry):
                    acc, m_i, l_i = carry
                    g_step = step0 + kv_step
                    slot = lax.rem(g_step, jnp.array(stages, g_step.dtype))

                    def c_qk(acc_ref):
                        plgpu.wgmma(acc_ref, q_cur, k_smem.at[slot].transpose((1, 0)))
                        return acc_ref[...]

                    qk = pl.run_scoped(c_qk, plgpu.ACC((block_q, block_kv), jnp.float32))
                    plgpu.barrier_arrive(k_cons.at[slot])

                    qk = qk * scale_log2e + b_smem[wg_idx, kv_step].astype(jnp.float32)
                    m_ij = jnp.maximum(m_i, qk.max(axis=1))
                    alpha = jnp.exp2(m_i - m_ij)
                    p = jnp.exp2(qk - lax.broadcast_in_dim(m_ij, qk.shape, [0]))
                    m_i = m_ij
                    acc = acc * lax.broadcast_in_dim(alpha, acc.shape, [0])
                    l_i = l_i * alpha + p.sum(axis=1)
                    p16 = p.astype(dtype)

                    plgpu.barrier_wait(v_bar.at[slot])

                    def c_pv(acc_ref):
                        plgpu.wgmma(acc_ref, p16, v_smem.at[slot])
                        next_kv = kv_step + 1
                        next_slot = lax.rem(g_step + 1, jnp.array(stages, g_step.dtype))

                        @pl.when(next_kv < kv_steps)
                        def _w():
                            plgpu.barrier_wait(k_bar.at[next_slot])

                    acc = pl.run_state(c_pv)(plgpu.ACC.init(acc))
                    plgpu.barrier_arrive(v_cons.at[slot])
                    return acc, m_i, l_i

                acc, m_i, l_i = lax.fori_loop(0, kv_steps, kv_loop, (acc, m_i, l_i))
                plgpu.barrier_arrive(q_cons.at[rslot])
                acc = acc / lax.broadcast_in_dim(l_i, (block_q, head_dim), [0])
                plgpu.barrier_wait(g_bar.at[rslot])
                acc = acc * jax.nn.sigmoid(g_smem[rslot, wg_idx].astype(jnp.float32))
                plgpu.barrier_arrive(g_cons.at[rslot])

                plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                o_smem[wg_idx] = acc.astype(dtype)
                plgpu.commit_smem()
                plgpu.copy_smem_to_gmem(
                    o_smem.at[wg_idx], srow(out_ref, row, pl.ds(q_seq_base, block_q), head)
                )

            lax.fori_loop(0, rows_per_cta, row_loop, None)
            plgpu.wait_smem_to_gmem(0)

        @pl.when(wg_idx == num_compute_wgs)
        def _mem():
            for kvi in range(kv_steps):
                kv_s = pl.ds(kvi * block_kv, block_kv)
                for w in range(num_compute_wgs):
                    plgpu.copy_gmem_to_smem(
                        bias_ref.at[head, pl.ds(q_base0 + w * block_q, block_q), kv_s],
                        b_smem.at[w, kvi],
                        b_bar.at[0],
                    )
            for ri in range(min(2, rows_per_cta)):
                for w in range(num_compute_wgs):
                    qs = pl.ds(q_base0 + w * block_q, block_q)
                    plgpu.copy_gmem_to_smem(
                        srow(q_ref, row_base + ri, qs, head), q_smem.at[ri, w], q_bar.at[ri]
                    )
                    plgpu.copy_gmem_to_smem(
                        srow(g_ref, row_base + ri, qs, head), g_smem.at[ri, w], g_bar.at[ri]
                    )
            total_steps = rows_per_cta * kv_steps
            for i in range(stages):
                ri, kvi = i // kv_steps, i % kv_steps
                kv_s = pl.ds(kvi * block_kv, block_kv)
                plgpu.copy_gmem_to_smem(
                    srow(k_ref, row_base + ri, kv_s, head), k_smem.at[i], k_bar.at[i]
                )
                plgpu.copy_gmem_to_smem(
                    srow(v_ref, row_base + ri, kv_s, head), v_smem.at[i], v_bar.at[i]
                )

            @pl.loop(0, total_steps - stages)
            def _sl(s):
                tma_s = s + stages
                slot = lax.rem(s, jnp.array(stages, s.dtype))
                ri = lax.div(tma_s, jnp.array(kv_steps, s.dtype))
                kvi = lax.rem(tma_s, jnp.array(kv_steps, s.dtype))
                kv_s = pl.ds(kvi * block_kv, block_kv)
                plgpu.barrier_wait(k_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    srow(k_ref, row_base + ri, kv_s, head), k_smem.at[slot], k_bar.at[slot]
                )
                plgpu.barrier_wait(v_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    srow(v_ref, row_base + ri, kv_s, head), v_smem.at[slot], v_bar.at[slot]
                )

                @pl.when((kvi == 0) & (ri >= 2))
                def _pref():
                    rslot = lax.rem(ri, jnp.array(2, ri.dtype))
                    plgpu.barrier_wait(q_cons.at[rslot])
                    plgpu.barrier_wait(g_cons.at[rslot])
                    for w in range(num_compute_wgs):
                        qs = pl.ds(q_base0 + w * block_q, block_q)
                        plgpu.copy_gmem_to_smem(
                            srow(q_ref, row_base + ri, qs, head),
                            q_smem.at[rslot, w],
                            q_bar.at[rslot],
                        )
                        plgpu.copy_gmem_to_smem(
                            srow(g_ref, row_base + ri, qs, head),
                            g_smem.at[rslot, w],
                            g_bar.at[rslot],
                        )

    def entry(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref):
        pl.run_scoped(
            lambda *args: kernel(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref, args),
            [
                plgpu.SMEM((2, num_compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((num_compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((2, num_compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM(
                    (num_compute_wgs, kv_steps, block_q, block_kv), dtype, transforms=b_transforms
                ),
            ],
            (
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs * kv_steps, num_barriers=1),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
            ),
            collective_axes="wg",
        )

    grid = (num_heads, num_q_tiles, num_rg) if not col_mode else (num_rg, num_q_tiles, num_heads)
    gnames = ("head", "q_tile", "row_group") if not col_mode else ("row_group", "q_tile", "head")
    return plgpu.kernel(
        entry,
        out_type=jax.ShapeDtypeStruct(q.shape, dtype),
        grid=grid,
        grid_names=gnames,
        num_threads=num_compute_wgs + 1,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(approx_math=True),
    )(q, k, v, g, bias_l2)


def _launch_tri_attn_streaming(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    bias_l2: jax.Array,
    *,
    col_mode: bool,
) -> jax.Array:
    """General streaming-bias Hopper Mosaic GPU TriangleAttention for arbitrary T (multiple of 128)
    and D in {32, 64, 128}."""
    if col_mode:
        seq_len, rows, num_heads, head_dim = q.shape
    else:
        rows, seq_len, num_heads, head_dim = q.shape
    dtype = q.dtype
    block_q = 64
    block_kv = 64
    num_q_tiles = seq_len // (2 * block_q)
    kv_steps = seq_len // block_kv
    stages = 2
    scale_log2e = (head_dim**-0.5) * _LOG2E

    d_swizzle = plgpu.find_swizzle(min(64, head_dim) * jnp.dtype(dtype).itemsize * 8)
    d_transforms = (
        plgpu.TilingTransform((8, d_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(d_swizzle),
    )
    b_swizzle = plgpu.find_swizzle(block_kv * jnp.dtype(dtype).itemsize * 8)
    b_transforms = (
        plgpu.TilingTransform((8, b_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(b_swizzle),
    )

    def srow(ref, r_idx, seq_s, h_idx):
        return ref.at[seq_s, r_idx, h_idx] if col_mode else ref.at[r_idx, seq_s, h_idx]

    def kernel(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref, scoped):
        row = lax.axis_index("row")
        head = lax.axis_index("head")
        q_tile = lax.axis_index("q_tile")
        wg_idx = lax.axis_index("wg")

        qo_smem2, k_smem, v_smem, b_smem = scoped[0]
        k_bar, v_bar, b_bar, q_bar = scoped[1]
        k_cons, v_cons, b_cons = scoped[2]
        sched_bar = scoped[3]

        def sched():
            plgpu.barrier_arrive(sched_bar)
            plgpu.barrier_wait(sched_bar)

        @pl.when(wg_idx < 2)
        def _compute():
            plgpu.set_max_registers(232, action="increase")
            qo_smem = qo_smem2.at[wg_idx]
            q_seq_base = q_tile * (2 * block_q) + wg_idx * block_q

            plgpu.copy_gmem_to_smem(
                srow(q_ref, row, pl.ds(q_seq_base, block_q), head), qo_smem, q_bar.at[wg_idx]
            )
            plgpu.barrier_wait(q_bar.at[wg_idx])

            m_i = plgpu.layout_cast(
                jnp.full((block_q,), -jnp.inf, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
            )
            l_i = plgpu.layout_cast(
                jnp.full((block_q,), 0.0, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
            )
            acc = plgpu.layout_cast(
                jnp.full((block_q, head_dim), 0.0, jnp.float32), plgpu.Layout.WGMMA
            )

            plgpu.barrier_wait(k_bar.at[0])
            plgpu.barrier_wait(b_bar.at[0])
            pl.when(wg_idx == 1)(sched)

            def kv_loop(kv_step, carry):
                acc, m_i, l_i = carry
                slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))

                def c_qk(acc_ref):
                    plgpu.wgmma(acc_ref, qo_smem, k_smem.at[slot].transpose((1, 0)))
                    sched()
                    return acc_ref[...]

                qk = pl.run_scoped(c_qk, plgpu.ACC((block_q, block_kv), jnp.float32))
                plgpu.barrier_arrive(k_cons.at[slot])

                b_val = b_smem[slot, wg_idx].astype(jnp.float32)
                plgpu.barrier_arrive(b_cons.at[slot])
                qk = qk * scale_log2e + b_val

                m_ij = jnp.maximum(m_i, qk.max(axis=1))
                alpha = jnp.exp2(m_i - m_ij)
                m_i = m_ij
                p = jnp.exp2(qk - lax.broadcast_in_dim(m_ij, qk.shape, [0]))
                acc = acc * lax.broadcast_in_dim(alpha, acc.shape, [0])
                l_i = l_i * alpha + p.sum(axis=1)
                p16 = p.astype(dtype)

                acc, l_i, m_i, p16 = lax.optimization_barrier((acc, l_i, m_i, p16))
                plgpu.barrier_arrive(sched_bar)
                plgpu.barrier_wait(v_bar.at[slot])
                plgpu.barrier_wait(sched_bar)

                def c_pv(acc_ref):
                    plgpu.wgmma(acc_ref, p16, v_smem.at[slot])
                    next_step = kv_step + 1
                    next_slot = lax.rem(next_step, jnp.array(stages, kv_step.dtype))

                    @pl.when(next_step < kv_steps)
                    def _w():
                        plgpu.barrier_wait(k_bar.at[next_slot])
                        plgpu.barrier_wait(b_bar.at[next_slot])

                acc = pl.run_state(c_pv)(plgpu.ACC.init(acc))
                plgpu.barrier_arrive(v_cons.at[slot])
                return acc, m_i, l_i

            acc, m_i, l_i = lax.fori_loop(0, kv_steps, kv_loop, (acc, m_i, l_i))
            pl.when(wg_idx == 0)(sched)

            plgpu.copy_gmem_to_smem(
                srow(g_ref, row, pl.ds(q_seq_base, block_q), head), qo_smem, q_bar.at[wg_idx]
            )
            acc = acc / lax.broadcast_in_dim(l_i, (block_q, head_dim), [0])
            plgpu.barrier_wait(q_bar.at[wg_idx])
            acc = acc * jax.nn.sigmoid(qo_smem[...].astype(jnp.float32))
            qo_smem[...] = acc.astype(dtype)
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(qo_smem, srow(out_ref, row, pl.ds(q_seq_base, block_q), head))
            plgpu.wait_smem_to_gmem(0)

        @pl.when(wg_idx == 2)
        def _mem():
            plgpu.set_max_registers(40, action="decrease")
            q_base0 = q_tile * (2 * block_q)
            q_base1 = q_base0 + block_q
            for i in range(stages):
                kv_s = pl.ds(i * block_kv, block_kv)
                plgpu.copy_gmem_to_smem(srow(k_ref, row, kv_s, head), k_smem.at[i], k_bar.at[i])
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base0, block_q), kv_s], b_smem.at[i, 0], b_bar.at[i]
                )
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base1, block_q), kv_s], b_smem.at[i, 1], b_bar.at[i]
                )
                plgpu.copy_gmem_to_smem(srow(v_ref, row, kv_s, head), v_smem.at[i], v_bar.at[i])

            @pl.loop(0, kv_steps - stages)
            def _kv(kv_step):
                tma_step = kv_step + stages
                slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))
                kv_s = pl.ds(tma_step * block_kv, block_kv)
                plgpu.barrier_wait(k_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    srow(k_ref, row, kv_s, head), k_smem.at[slot], k_bar.at[slot]
                )
                plgpu.barrier_wait(b_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base0, block_q), kv_s],
                    b_smem.at[slot, 0],
                    b_bar.at[slot],
                )
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base1, block_q), kv_s],
                    b_smem.at[slot, 1],
                    b_bar.at[slot],
                )
                plgpu.barrier_wait(v_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    srow(v_ref, row, kv_s, head), v_smem.at[slot], v_bar.at[slot]
                )

    def entry(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref):
        compute_wgs = 2
        pl.run_scoped(
            lambda *args: kernel(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref, args),
            [
                plgpu.SMEM((compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM(
                    (stages, compute_wgs, block_q, block_kv), dtype, transforms=b_transforms
                ),
            ],
            (
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_arrivals=2, num_barriers=stages),
                plgpu.Barrier(num_barriers=compute_wgs),
            ),
            (
                plgpu.Barrier(num_arrivals=compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=compute_wgs, num_barriers=stages),
            ),
            plgpu.Barrier(num_arrivals=compute_wgs),
            collective_axes="wg",
        )

    return plgpu.kernel(
        entry,
        out_type=jax.ShapeDtypeStruct(q.shape, dtype),
        grid=(num_heads, num_q_tiles, rows),
        grid_names=("head", "q_tile", "row"),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(approx_math=True),
    )(q, k, v, g, bias_l2)


def _launch_mgpu_tri_attn(
    q: Float[Array, "A B H D"],
    k: Float[Array, "A B H D"],
    v: Float[Array, "A B H D"],
    g: Float[Array, "A B H D"],
    bias: Float[Array, "H T T"],
    *,
    col_mode: bool = False,
) -> Float[Array, "A B H D"]:
    seq_axis = 0 if col_mode else 1
    row_axis = 1 if col_mode else 0
    seq_len = q.shape[seq_axis]
    rows = q.shape[row_axis]
    num_heads, head_dim = q.shape[2], q.shape[3]

    # Pre-scale bias by log2(e) safely (clamp extreme negative masks so bf16 never overflows).
    bias_l2 = (jnp.maximum(bias.astype(jnp.float32), -1e9) * _LOG2E).astype(jnp.bfloat16)

    seq_pad = -seq_len % _TRI_ATTN_SEQ_ALIGN
    if seq_pad:
        pad_seq = [(0, seq_pad), (0, 0), (0, 0), (0, 0)] if col_mode else [
            (0, 0), (0, seq_pad), (0, 0), (0, 0)
        ]
        q, k, v, g = (jnp.pad(x, pad_seq) for x in (q, k, v, g))
        bias_l2 = jnp.pad(bias_l2, [(0, 0), (0, seq_pad), (0, 0)])
        bias_l2 = jnp.pad(
            bias_l2, [(0, 0), (0, 0), (0, seq_pad)], constant_values=jnp.bfloat16(-1e9)
        )
    t_pad = seq_len + seq_pad

    use_pinned = (t_pad in (128, 256, 384, 512) and head_dim == 32) or (
        t_pad == 128 and head_dim == 64
    )
    if use_pinned:
        num_q_tiles = 1 if t_pad == 256 else t_pad // 128
        target_ctas = max(256, 2 * _num_sms())
        raw_rpc = max(2, min(16, (num_heads * num_q_tiles * rows) // target_ctas))
        rpc = 1 << (raw_rpc.bit_length() - 1)
        rpc = max(2, min(16, rpc))
        row_pad = -rows % rpc
        if row_pad:
            pad_r = [(0, 0), (0, row_pad), (0, 0), (0, 0)] if col_mode else [
                (0, row_pad), (0, 0), (0, 0), (0, 0)
            ]
            q, k, v, g = (jnp.pad(x, pad_r) for x in (q, k, v, g))
        out = _launch_tri_attn_pinned(q, k, v, g, bias_l2, col_mode=col_mode, rows_per_cta=rpc)
        if row_pad:
            out = out[:, :rows] if col_mode else out[:rows]
    else:
        out = _launch_tri_attn_streaming(q, k, v, g, bias_l2, col_mode=col_mode)

    if seq_pad:
        out = out[:seq_len] if col_mode else out[:, :seq_len]
    return out


def _make_tri_attn_op(col_mode: bool):
    @jax.custom_batching.custom_vmap
    def primal(q, k, v, g, bias):
        return _launch_mgpu_tri_attn(q, k, v, g, bias, col_mode=col_mode)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, q, k, v, g, bias):
        args = [
            x if b else jnp.broadcast_to(x, (axis_size, *x.shape))
            for x, b in zip((q, k, v, g, bias), in_batched)
        ]
        # Fold vmap axis into heads axis: [V, A, B, H, D] -> [A, B, V*H, D]
        fold_q = lambda x: jnp.moveaxis(x, 0, -3).reshape(*x.shape[1:3], -1, x.shape[-1])
        q_f, k_f, v_f, g_f = (fold_q(x) for x in args[:4])
        bias_f = args[4].reshape(-1, *args[4].shape[-2:])
        out_f = primal(q_f, k_f, v_f, g_f, bias_f)
        out = jnp.moveaxis(out_f.reshape(*out_f.shape[:2], axis_size, -1, out_f.shape[-1]), -3, 0)
        return out, True

    @jax.custom_vjp
    def wrapped(q, k, v, g, bias):
        return primal(q, k, v, g, bias)

    def fwd(q, k, v, g, bias):
        return primal(q, k, v, g, bias), (q, k, v, g, bias)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(functools.partial(_ref_tri_attn, col_mode=col_mode), *res)
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


_MGPU_TRI_ATTN_OPS = {
    False: _make_tri_attn_op(False),
    True: _make_tri_attn_op(True),
}


def can_use_mgpu_tri_attn(
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    bias: Array,
    *,
    col_mode: bool = False,
) -> bool:
    """Return True if the Hopper Mosaic GPU TriangleAttention kernel handles these shapes."""
    if not is_supported():
        return False
    if q.ndim != 4 or not (q.shape == k.shape == v.shape == g.shape):
        return False
    if not all(x.dtype == jnp.bfloat16 for x in (q, k, v, g, bias)):
        return False
    seq_len = q.shape[0] if col_mode else q.shape[1]
    rows = q.shape[1] if col_mode else q.shape[0]
    num_heads, head_dim = q.shape[2], q.shape[3]
    return (
        bias.shape == (num_heads, seq_len, seq_len)
        and head_dim in (32, 64, 128)
        and seq_len >= 64
        and rows >= 32
    )


def triangle_attention(
    q: Float[Array, "A B H D"],
    k: Float[Array, "A B H D"],
    v: Float[Array, "A B H D"],
    g: Float[Array, "A B H D"],
    bias: Float[Array, "H T T"],
    *,
    col_mode: bool = False,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "A B H D"]:
    """Compute fused gated triangle attention `softmax(q k^T / sqrt(D) + bias) v * sigmoid(g)`.

    When `col_mode=False`, tensors have shape `[R, T, H, D]` (attending along axis 1).
    When `col_mode=True`, tensors have shape `[T, R, H, D]` (attending along axis 0 without
    explicit `swapaxes` copies). Falls back to cuDNN / pure JAX on non-Hopper devices or
    unsupported shapes.
    """
    if use_mosaic_gpu and can_use_mgpu_tri_attn(q, k, v, g, bias, col_mode=col_mode):
        return _MGPU_TRI_ATTN_OPS[col_mode](q, k, v, g, bias)
    return _ref_tri_attn(q, k, v, g, bias, col_mode=col_mode)


# ---------------------------------------------------------------------------
# Hopper (SM90) Mosaic GPU Fused QKVG Diffusion Attention
# ---------------------------------------------------------------------------


def qkvg_seq_align(seq_len: int, head_dim: int) -> int:
    """Return the padded sequence length (multiple of 64) used by `fused_qkvg_attention`."""
    if seq_len >= 256 and head_dim <= 64:
        align = 256
    else:
        align = 128
    return max(128, -(-seq_len // align) * align)


def _ref_qkvg_attn(
    qkvg: Float[Array, "B M 4 H D"],
    bias: Float[Array, "H M M"],
    *,
    bias_is_log2e: bool = False,
) -> Float[Array, "B M H D"]:
    b_eff = (bias.astype(jnp.float32) / _LOG2E).astype(bias.dtype) if bias_is_log2e else bias
    q, k, v, g = qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3]
    seq_len, head_dim = q.shape[1], q.shape[-1]
    if seq_len % 16 == 0 and head_dim % 8 == 0 and head_dim <= 128:
        o = jax.nn.dot_product_attention(q, k, v, bias=b_eff[None], implementation="cudnn")
    else:
        o = jax.nn.dot_product_attention(q, k, v, bias=b_eff[None])
    return o * jax.nn.sigmoid(g).astype(o.dtype)


def _launch_mgpu_qkvg_attn(
    qkvg: Float[Array, "B M 4 H D"],
    bias: Float[Array, "H M M"],
    *,
    bias_is_log2e: bool = False,
) -> Float[Array, "B M H D"]:
    batch, seq_len, _, num_heads, head_dim = qkvg.shape
    dtype = qkvg.dtype
    block_q = 64
    block_kv = 64
    stages = 2
    t_pad = qkvg_seq_align(seq_len, head_dim)
    num_compute_wgs = 4 if (t_pad % 256 == 0 and head_dim <= 64) else 2
    cta_q = num_compute_wgs * block_q
    num_q_tiles = t_pad // cta_q
    kv_steps = t_pad // block_kv
    scale_log2e = (head_dim**-0.5) * _LOG2E

    if bias_is_log2e:
        bias_l2 = bias
    else:
        bias_l2 = (jnp.maximum(bias.astype(jnp.float32), -1e9) * _LOG2E).astype(jnp.bfloat16)

    seq_pad = t_pad - seq_len
    if seq_pad:
        qkvg = jnp.pad(qkvg, [(0, 0), (0, seq_pad), (0, 0), (0, 0), (0, 0)])
        bias_l2 = jnp.pad(bias_l2, [(0, 0), (0, seq_pad), (0, 0)])
        bias_l2 = jnp.pad(
            bias_l2, [(0, 0), (0, 0), (0, seq_pad)], constant_values=jnp.bfloat16(-1e9)
        )

    d_swizzle = plgpu.find_swizzle(min(64, head_dim) * jnp.dtype(dtype).itemsize * 8)
    d_transforms = (
        plgpu.TilingTransform((8, d_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(d_swizzle),
    )
    b_swizzle = plgpu.find_swizzle(block_kv * jnp.dtype(dtype).itemsize * 8)
    b_transforms = (
        plgpu.TilingTransform((8, b_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(b_swizzle),
    )

    def kernel(qkvg_ref, bias_ref, out_ref, scoped):
        b = lax.axis_index("b")
        q_tile = lax.axis_index("q_tile")
        head = lax.axis_index("head")
        wg_idx = lax.axis_index("wg")

        qo_smem2, k_smem, v_smem, b_smem = scoped[0]
        k_bar, v_bar, b_bar, q_bar, k_cons, v_cons, b_cons = scoped[1]
        q_base0 = q_tile * cta_q

        @pl.when(wg_idx < num_compute_wgs)
        def _compute():
            qo_smem = qo_smem2.at[wg_idx]
            q_seq_base = q_base0 + wg_idx * block_q
            plgpu.copy_gmem_to_smem(
                qkvg_ref.at[b, pl.ds(q_seq_base, block_q), 0, head], qo_smem, q_bar.at[wg_idx]
            )
            plgpu.barrier_wait(q_bar.at[wg_idx])

            m_i = plgpu.layout_cast(
                jnp.full((block_q,), -jnp.inf, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
            )
            l_i = plgpu.layout_cast(
                jnp.full((block_q,), 0.0, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
            )
            acc = plgpu.layout_cast(
                jnp.full((block_q, head_dim), 0.0, jnp.float32), plgpu.Layout.WGMMA
            )

            plgpu.barrier_wait(k_bar.at[0])
            plgpu.barrier_wait(b_bar.at[0])

            def kv_loop(kv_step, carry):
                acc, m_i, l_i = carry
                slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))

                def c_qk(acc_ref):
                    plgpu.wgmma(acc_ref, qo_smem, k_smem.at[slot].transpose((1, 0)))
                    return acc_ref[...]

                qk = pl.run_scoped(c_qk, plgpu.ACC((block_q, block_kv), jnp.float32))
                plgpu.barrier_arrive(k_cons.at[slot])

                b_val = b_smem[slot, wg_idx].astype(jnp.float32)
                plgpu.barrier_arrive(b_cons.at[slot])
                qk = qk * scale_log2e + b_val

                m_ij = jnp.maximum(m_i, qk.max(axis=1))
                alpha = jnp.exp2(m_i - m_ij)
                p = jnp.exp2(qk - lax.broadcast_in_dim(m_ij, qk.shape, [0]))
                m_i = m_ij
                acc = acc * lax.broadcast_in_dim(alpha, acc.shape, [0])
                l_i = l_i * alpha + p.sum(axis=1)
                p16 = p.astype(dtype)

                plgpu.barrier_wait(v_bar.at[slot])

                def c_pv(acc_ref):
                    plgpu.wgmma(acc_ref, p16, v_smem.at[slot])
                    next_kv = kv_step + 1
                    next_slot = lax.rem(next_kv, jnp.array(stages, kv_step.dtype))

                    @pl.when(next_kv < kv_steps)
                    def _w():
                        plgpu.barrier_wait(k_bar.at[next_slot])
                        plgpu.barrier_wait(b_bar.at[next_slot])

                acc = pl.run_state(c_pv)(plgpu.ACC.init(acc))
                plgpu.barrier_arrive(v_cons.at[slot])
                return acc, m_i, l_i

            acc, m_i, l_i = lax.fori_loop(0, kv_steps, kv_loop, (acc, m_i, l_i))
            plgpu.copy_gmem_to_smem(
                qkvg_ref.at[b, pl.ds(q_seq_base, block_q), 3, head], qo_smem, q_bar.at[wg_idx]
            )
            acc = acc / lax.broadcast_in_dim(l_i, (block_q, head_dim), [0])
            plgpu.barrier_wait(q_bar.at[wg_idx])
            acc = acc * jax.nn.sigmoid(qo_smem[...].astype(jnp.float32))
            qo_smem[...] = acc.astype(dtype)
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(qo_smem, out_ref.at[b, pl.ds(q_seq_base, block_q), head])
            plgpu.wait_smem_to_gmem(0)

        @pl.when(wg_idx == num_compute_wgs)
        def _mem():
            for i in range(stages):
                kv_s = pl.ds(i * block_kv, block_kv)
                plgpu.copy_gmem_to_smem(qkvg_ref.at[b, kv_s, 1, head], k_smem.at[i], k_bar.at[i])
                for w in range(num_compute_wgs):
                    plgpu.copy_gmem_to_smem(
                        bias_ref.at[head, pl.ds(q_base0 + w * block_q, block_q), kv_s],
                        b_smem.at[i, w],
                        b_bar.at[i],
                    )
                plgpu.copy_gmem_to_smem(qkvg_ref.at[b, kv_s, 2, head], v_smem.at[i], v_bar.at[i])

            @pl.loop(0, kv_steps - stages)
            def _sl(s):
                tma_s = s + stages
                slot = lax.rem(s, jnp.array(stages, s.dtype))
                kv_s = pl.ds(tma_s * block_kv, block_kv)
                plgpu.barrier_wait(k_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    qkvg_ref.at[b, kv_s, 1, head], k_smem.at[slot], k_bar.at[slot]
                )
                plgpu.barrier_wait(b_cons.at[slot])
                for w in range(num_compute_wgs):
                    plgpu.copy_gmem_to_smem(
                        bias_ref.at[head, pl.ds(q_base0 + w * block_q, block_q), kv_s],
                        b_smem.at[slot, w],
                        b_bar.at[slot],
                    )
                plgpu.barrier_wait(v_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    qkvg_ref.at[b, kv_s, 2, head], v_smem.at[slot], v_bar.at[slot]
                )

    def entry(qkvg_ref, bias_ref, out_ref):
        pl.run_scoped(
            lambda *args: kernel(qkvg_ref, bias_ref, out_ref, args),
            [
                plgpu.SMEM((num_compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM(
                    (stages, num_compute_wgs, block_q, block_kv), dtype, transforms=b_transforms
                ),
            ],
            (
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_barriers=num_compute_wgs),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
            ),
            collective_axes="wg",
        )

    out = plgpu.kernel(
        entry,
        out_type=jax.ShapeDtypeStruct((batch, t_pad, num_heads, head_dim), dtype),
        grid=(batch, num_q_tiles, num_heads),
        grid_names=("b", "q_tile", "head"),
        num_threads=num_compute_wgs + 1,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(approx_math=True),
    )(qkvg, bias_l2)
    return out[:, :seq_len] if seq_pad else out


def _make_qkvg_attn_op(bias_is_log2e: bool):
    @jax.custom_batching.custom_vmap
    def primal(qkvg, bias):
        return _launch_mgpu_qkvg_attn(qkvg, bias, bias_is_log2e=bias_is_log2e)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, qkvg, bias):
        b_qkvg, b_bias = in_batched
        if not b_bias:
            q_b = qkvg if b_qkvg else jnp.broadcast_to(qkvg, (axis_size, *qkvg.shape))
            b_orig = q_b.shape[1]
            out = primal(q_b.reshape(axis_size * b_orig, *q_b.shape[2:]), bias)
            return out.reshape(axis_size, b_orig, *out.shape[1:]), True
        q_b = qkvg if b_qkvg else jnp.broadcast_to(qkvg, (axis_size, *qkvg.shape))
        return (
            jax.vmap(functools.partial(_ref_qkvg_attn, bias_is_log2e=bias_is_log2e))(q_b, bias),
            True,
        )

    @jax.custom_vjp
    def wrapped(qkvg, bias):
        return primal(qkvg, bias)

    def fwd(qkvg, bias):
        return primal(qkvg, bias), (qkvg, bias)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(functools.partial(_ref_qkvg_attn, bias_is_log2e=bias_is_log2e), *res)
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


_MGPU_QKVG_ATTN_OPS = {
    False: _make_qkvg_attn_op(False),
    True: _make_qkvg_attn_op(True),
}


def can_use_mgpu_qkvg_attn(qkvg: Array, bias: Array) -> bool:
    """Return True if Hopper Mosaic GPU `fused_qkvg_attention` supports these shapes."""
    if not is_supported():
        return False
    if qkvg.ndim not in (4, 5) or qkvg.shape[-3] != 4:
        return False
    if qkvg.dtype != jnp.bfloat16 or bias.dtype != jnp.bfloat16:
        return False
    seq_len, num_heads, head_dim = qkvg.shape[-4], qkvg.shape[-2], qkvg.shape[-1]
    return (
        bias.shape == (num_heads, seq_len, seq_len)
        and seq_len >= 64
        and head_dim in (32, 48, 64, 128)
    )


def fused_qkvg_attention(
    qkvg: Float[Array, "... M 4 H D"],
    bias: Float[Array, "H M M"],
    *,
    bias_is_log2e: bool = False,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "... M H D"]:
    """Compute `softmax(Q K^T / sqrt(D) + bias) V * sigmoid(G)` directly from fused `qkvg`.

    Accepts unbatched `[M, 4, H, D]` (combining cleanly with `jax.vmap` over samples) or
    batched `[B, M, 4, H, D]`. Falls back to cuDNN / pure JAX when unsupported.
    """
    unbatched = qkvg.ndim == 4
    q5 = qkvg[None] if unbatched else qkvg
    if use_mosaic_gpu and can_use_mgpu_qkvg_attn(q5, bias):
        out = _MGPU_QKVG_ATTN_OPS[bias_is_log2e](q5, bias)
    else:
        out = _ref_qkvg_attn(q5, bias, bias_is_log2e=bias_is_log2e)
    return out[0] if unbatched else out


# ---------------------------------------------------------------------------
# Hopper (SM90) Mosaic GPU Local Window Atom Attention (CenteredWindows 32x128)
# ---------------------------------------------------------------------------


def _ref_local_window_attn(
    q: Float[Array, "B N H D"],
    k: Float[Array, "B N H D"],
    v: Float[Array, "B N H D"],
    g: Float[Array, "B N H D"],
    bias: Float[Array, "H NW 32 128"],
    *,
    bias_is_log2e: bool = False,
) -> Float[Array, "B N H D"]:
    batch, num_atoms, num_heads, head_dim = q.shape
    num_windows = bias.shape[1]
    pad = num_windows * 32 - num_atoms
    b_eff = (bias.astype(jnp.float32) / _LOG2E).astype(bias.dtype) if bias_is_log2e else bias
    idx = jnp.arange(num_windows)[:, None] * 32 - 48 + jnp.arange(128)[None, :]
    idx_clip = jnp.clip(idx, 0, num_atoms - 1)
    q_w = (
        jnp.pad(q, [(0, 0), (0, pad), (0, 0), (0, 0)]) if pad else q
    ).reshape(batch, num_windows, 32, num_heads, head_dim)
    k_w = k[:, idx_clip]
    v_w = v[:, idx_clip]

    def one_sample(qs, ks, vs):
        return jax.vmap(
            lambda q0, k0, v0, b0: jax.nn.dot_product_attention(q0, k0, v0, bias=b0),
            in_axes=(0, 0, 0, 1),
        )(qs, ks, vs, b_eff)

    out = jax.vmap(one_sample)(q_w, k_w, v_w).reshape(batch, num_windows * 32, num_heads, head_dim)
    out = out[:, :num_atoms]
    return out * jax.nn.sigmoid(g).astype(out.dtype)


def _launch_mgpu_local_window_attn(
    q: Float[Array, "B N H D"],
    k: Float[Array, "B N H D"],
    v: Float[Array, "B N H D"],
    g: Float[Array, "B N H D"],
    bias: Float[Array, "H NW 32 128"],
    *,
    bias_is_log2e: bool = False,
) -> Float[Array, "B N H D"]:
    batch, num_atoms, num_heads, head_dim = q.shape
    dtype = q.dtype
    num_windows = bias.shape[1]
    n_pad = num_windows * 32
    pad_r = n_pad - num_atoms
    scale_log2e = (head_dim**-0.5) * _LOG2E

    if bias_is_log2e:
        bias_l2 = bias
    else:
        bias_l2 = (jnp.maximum(bias.astype(jnp.float32), -1e9) * _LOG2E).astype(jnp.bfloat16)

    q_p = jnp.pad(q, [(0, 0), (0, pad_r), (0, 0), (0, 0)]) if pad_r else q
    g_p = jnp.pad(g, [(0, 0), (0, pad_r), (0, 0), (0, 0)]) if pad_r else g
    k_p = jnp.pad(k, [(0, 0), (48, 48 + pad_r), (0, 0), (0, 0)])
    v_p = jnp.pad(v, [(0, 0), (48, 48 + pad_r), (0, 0), (0, 0)])

    d_swizzle = plgpu.find_swizzle(head_dim * jnp.dtype(dtype).itemsize * 8)
    d_transforms = (
        plgpu.TilingTransform((8, d_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(d_swizzle),
    )
    b_swizzle = plgpu.find_swizzle(64 * jnp.dtype(dtype).itemsize * 8)
    b_transforms = (
        plgpu.TilingTransform((8, b_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(b_swizzle),
    )

    def kernel(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref, scoped):
        w_idx = lax.axis_index("window")
        head = lax.axis_index("head")
        qo_smem, k_smem, v_smem, b_smem = scoped[0]
        bar1, bar3 = scoped[1]
        q_base = w_idx * 32

        b_smem[...] = plgpu.layout_cast(jnp.zeros((64, 128), dtype), plgpu.Layout.WGMMA)
        qo_smem[...] = plgpu.layout_cast(jnp.zeros((64, head_dim), dtype), plgpu.Layout.WGMMA)
        plgpu.commit_smem()
        plgpu.copy_gmem_to_smem(bias_ref.at[head, w_idx], b_smem.at[pl.ds(0, 32)], bar1.at[0])
        plgpu.barrier_wait(bar1.at[0])

        def b_loop(bi, _):
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
            plgpu.copy_gmem_to_smem(
                q_ref.at[bi, pl.ds(q_base, 32), head], qo_smem.at[pl.ds(0, 32)], bar3.at[0]
            )
            plgpu.copy_gmem_to_smem(k_ref.at[bi, pl.ds(q_base, 128), head], k_smem, bar3.at[0])
            plgpu.copy_gmem_to_smem(v_ref.at[bi, pl.ds(q_base, 128), head], v_smem, bar3.at[0])
            plgpu.barrier_wait(bar3.at[0])

            def c_qk(acc_ref):
                plgpu.wgmma(acc_ref, qo_smem, k_smem.transpose((1, 0)))
                return acc_ref[...]

            qk = pl.run_scoped(c_qk, plgpu.ACC((64, 128), jnp.float32))
            plgpu.copy_gmem_to_smem(
                g_ref.at[bi, pl.ds(q_base, 32), head], qo_smem.at[pl.ds(0, 32)], bar1.at[0]
            )

            qk = qk * scale_log2e + b_smem[...].astype(jnp.float32)
            m = qk.max(axis=1)
            p = jnp.exp2(qk - lax.broadcast_in_dim(m, qk.shape, [0]))
            l = p.sum(axis=1)
            p16 = p.astype(dtype)

            def c_pv(acc_ref):
                plgpu.wgmma(acc_ref, p16, v_smem)
                return acc_ref[...]

            acc = pl.run_scoped(c_pv, plgpu.ACC((64, head_dim), jnp.float32))
            acc = acc / lax.broadcast_in_dim(l, (64, head_dim), [0])

            plgpu.barrier_wait(bar1.at[0])
            acc = acc * jax.nn.sigmoid(qo_smem[...].astype(jnp.float32))
            qo_smem[...] = acc.astype(dtype)
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(
                qo_smem.at[pl.ds(0, 32)], out_ref.at[bi, pl.ds(q_base, 32), head]
            )

        lax.fori_loop(0, batch, b_loop, None)
        plgpu.wait_smem_to_gmem(0)

    def entry(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref):
        pl.run_scoped(
            lambda *args: kernel(q_ref, k_ref, v_ref, g_ref, bias_ref, out_ref, args),
            [
                plgpu.SMEM((64, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((128, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((128, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((64, 128), dtype, transforms=b_transforms),
            ],
            (
                plgpu.Barrier(num_arrivals=1, num_barriers=1),
                plgpu.Barrier(num_arrivals=3, num_barriers=1),
            ),
        )

    out = plgpu.kernel(
        entry,
        out_type=jax.ShapeDtypeStruct((batch, n_pad, num_heads, head_dim), dtype),
        grid=(num_windows, num_heads),
        grid_names=("window", "head"),
        compiler_params=plgpu.CompilerParams(approx_math=True),
    )(q_p, k_p, v_p, g_p, bias_l2)
    return out[:, :num_atoms] if pad_r else out


def _make_local_window_attn_op(bias_is_log2e: bool):
    @jax.custom_batching.custom_vmap
    def primal(q, k, v, g, bias):
        return _launch_mgpu_local_window_attn(q, k, v, g, bias, bias_is_log2e=bias_is_log2e)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, q, k, v, g, bias):
        b_q, b_k, b_v, b_g, b_bias = in_batched
        bcast = lambda x, b: x if b else jnp.broadcast_to(x, (axis_size, *x.shape))
        qb, kb, vb, gb = (bcast(x, b) for x, b in zip((q, k, v, g), (b_q, b_k, b_v, b_g)))
        if not b_bias:
            b_orig = qb.shape[1]
            out = primal(
                qb.reshape(axis_size * b_orig, *qb.shape[2:]),
                kb.reshape(axis_size * b_orig, *kb.shape[2:]),
                vb.reshape(axis_size * b_orig, *vb.shape[2:]),
                gb.reshape(axis_size * b_orig, *gb.shape[2:]),
                bias,
            )
            return out.reshape(axis_size, b_orig, *out.shape[1:]), True
        return (
            jax.vmap(functools.partial(_ref_local_window_attn, bias_is_log2e=bias_is_log2e))(
                qb, kb, vb, gb, bias
            ),
            True,
        )

    @jax.custom_vjp
    def wrapped(q, k, v, g, bias):
        return primal(q, k, v, g, bias)

    def fwd(q, k, v, g, bias):
        return primal(q, k, v, g, bias), (q, k, v, g, bias)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(
            functools.partial(_ref_local_window_attn, bias_is_log2e=bias_is_log2e), *res
        )
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


_MGPU_LOCAL_WIN_OPS = {
    False: _make_local_window_attn_op(False),
    True: _make_local_window_attn_op(True),
}


def can_use_mgpu_local_window_attn(
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    bias: Array,
    *,
    queries: int = 32,
    keys: int = 128,
) -> bool:
    """Return True if Hopper Mosaic GPU `local_window_attention` supports these shapes."""
    if not is_supported() or queries != 32 or keys != 128:
        return False
    if q.ndim not in (3, 4) or not (q.shape == k.shape == v.shape == g.shape):
        return False
    if not all(x.dtype == jnp.bfloat16 for x in (q, k, v, g, bias)):
        return False
    num_atoms, num_heads, head_dim = q.shape[-3], q.shape[-2], q.shape[-1]
    num_windows = -(-num_atoms // 32)
    return (
        num_atoms >= 64
        and head_dim in (32, 64)
        and bias.shape == (num_heads, num_windows, 32, 128)
    )


def local_window_attention(
    q: Float[Array, "... N H D"],
    k: Float[Array, "... N H D"],
    v: Float[Array, "... N H D"],
    g: Float[Array, "... N H D"],
    bias: Float[Array, "H NW 32 128"],
    *,
    queries: int = 32,
    keys: int = 128,
    bias_is_log2e: bool = False,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "... N H D"]:
    """Compute gather-free centered-window atom attention with fused `sigmoid(g)` gating.

    Accepts unbatched `[N, H, D]` (combining cleanly with `jax.vmap` over samples) or batched
    `[B, N, H, D]`. Expects `bias` already masked for invalid keys (`CenteredWindows` 32x128).
    """
    unbatched = q.ndim == 3
    q4, k4, v4, g4 = (x[None] for x in (q, k, v, g)) if unbatched else (q, k, v, g)
    if use_mosaic_gpu and can_use_mgpu_local_window_attn(
        q4, k4, v4, g4, bias, queries=queries, keys=keys
    ):
        out = _MGPU_LOCAL_WIN_OPS[bias_is_log2e](q4, k4, v4, g4, bias)
    else:
        out = _ref_local_window_attn(q4, k4, v4, g4, bias, bias_is_log2e=bias_is_log2e)
    return out[0] if unbatched else out


# ---------------------------------------------------------------------------
# Hopper (SM90) Mosaic GPU Fused-QKVG TriangleAttention (zero jnp.split copy)
# ---------------------------------------------------------------------------


def _ref_tri_attn_qkvg(
    qkvg: Float[Array, "A B 4 H D"],
    bias: Float[Array, "H T T"],
    *,
    col_mode: bool = False,
    bias_is_log2e: bool = False,
) -> Float[Array, "A B H D"]:
    if bias_is_log2e:
        bias = (bias.astype(jnp.float32) * (1.0 / _LOG2E)).astype(bias.dtype)
    return _ref_tri_attn(
        qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3], bias, col_mode=col_mode
    )


def _launch_tri_attn_qkvg_pinned(
    qkvg: jax.Array,
    bias_l2: jax.Array,
    *,
    col_mode: bool,
    rows_per_cta: int,
) -> jax.Array:
    """Pinned-bias Mosaic GPU TriangleAttention reading Q/K/V/G directly from `[A, B, 4, H, D]`."""
    if col_mode:
        seq_len, rows, _, num_heads, head_dim = qkvg.shape
    else:
        rows, seq_len, _, num_heads, head_dim = qkvg.shape
    dtype = qkvg.dtype
    block_q = 64
    block_kv = 64
    num_compute_wgs = 4 if seq_len == 256 else 2
    cta_q = num_compute_wgs * block_q
    num_q_tiles = seq_len // cta_q
    kv_steps = seq_len // block_kv
    stages = 2
    num_rg = rows // rows_per_cta
    scale_log2e = (head_dim**-0.5) * _LOG2E

    d_swizzle = plgpu.find_swizzle(head_dim * jnp.dtype(dtype).itemsize * 8)
    d_transforms = (
        plgpu.TilingTransform((8, d_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(d_swizzle),
    )
    b_swizzle = plgpu.find_swizzle(block_kv * jnp.dtype(dtype).itemsize * 8)
    b_transforms = (
        plgpu.TilingTransform((8, b_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(b_swizzle),
    )

    def s_in(ref, r_idx, seq_s, part, h_idx):
        return (
            ref.at[seq_s, r_idx, part, h_idx] if col_mode else ref.at[r_idx, seq_s, part, h_idx]
        )

    def s_out(ref, r_idx, seq_s, h_idx):
        return ref.at[seq_s, r_idx, h_idx] if col_mode else ref.at[r_idx, seq_s, h_idx]

    def kernel(qkvg_ref, bias_ref, out_ref, scoped):
        head = lax.axis_index("head")
        q_tile = lax.axis_index("q_tile")
        rg = lax.axis_index("row_group")
        wg_idx = lax.axis_index("wg")

        q_smem, o_smem, g_smem, k_smem, v_smem, b_smem = scoped[0]
        k_bar, v_bar, b_bar, q_bar, g_bar, k_cons, v_cons, q_cons, g_cons = scoped[1]
        row_base = rg * rows_per_cta
        q_base0 = q_tile * cta_q

        @pl.when(wg_idx < num_compute_wgs)
        def _compute():
            q_seq_base = q_base0 + wg_idx * block_q
            plgpu.barrier_wait(b_bar.at[0])

            def row_loop(ri, _):
                row = row_base + ri
                rslot = lax.rem(ri, jnp.array(2, ri.dtype))
                plgpu.barrier_wait(q_bar.at[rslot])
                q_cur = q_smem.at[rslot, wg_idx]

                m_i = plgpu.layout_cast(
                    jnp.full((block_q,), -jnp.inf, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
                )
                l_i = plgpu.layout_cast(
                    jnp.full((block_q,), 0.0, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
                )
                acc = plgpu.layout_cast(
                    jnp.full((block_q, head_dim), 0.0, jnp.float32), plgpu.Layout.WGMMA
                )

                step0 = ri * kv_steps
                plgpu.barrier_wait(k_bar.at[lax.rem(step0, jnp.array(stages, step0.dtype))])

                def kv_loop(kv_step, carry):
                    acc, m_i, l_i = carry
                    g_step = step0 + kv_step
                    slot = lax.rem(g_step, jnp.array(stages, g_step.dtype))

                    def c_qk(acc_ref):
                        plgpu.wgmma(acc_ref, q_cur, k_smem.at[slot].transpose((1, 0)))
                        return acc_ref[...]

                    qk = pl.run_scoped(c_qk, plgpu.ACC((block_q, block_kv), jnp.float32))
                    plgpu.barrier_arrive(k_cons.at[slot])

                    qk = qk * scale_log2e + b_smem[wg_idx, kv_step].astype(jnp.float32)
                    m_ij = jnp.maximum(m_i, qk.max(axis=1))
                    alpha = jnp.exp2(m_i - m_ij)
                    p = jnp.exp2(qk - lax.broadcast_in_dim(m_ij, qk.shape, [0]))
                    m_i = m_ij
                    acc = acc * lax.broadcast_in_dim(alpha, acc.shape, [0])
                    l_i = l_i * alpha + p.sum(axis=1)
                    p16 = p.astype(dtype)

                    plgpu.barrier_wait(v_bar.at[slot])

                    def c_pv(acc_ref):
                        plgpu.wgmma(acc_ref, p16, v_smem.at[slot])
                        next_kv = kv_step + 1
                        next_slot = lax.rem(g_step + 1, jnp.array(stages, g_step.dtype))

                        @pl.when(next_kv < kv_steps)
                        def _w():
                            plgpu.barrier_wait(k_bar.at[next_slot])

                    acc = pl.run_state(c_pv)(plgpu.ACC.init(acc))
                    plgpu.barrier_arrive(v_cons.at[slot])
                    return acc, m_i, l_i

                acc, m_i, l_i = lax.fori_loop(0, kv_steps, kv_loop, (acc, m_i, l_i))
                plgpu.barrier_arrive(q_cons.at[rslot])
                acc = acc / lax.broadcast_in_dim(l_i, (block_q, head_dim), [0])
                plgpu.barrier_wait(g_bar.at[rslot])
                acc = acc * jax.nn.sigmoid(g_smem[rslot, wg_idx].astype(jnp.float32))
                plgpu.barrier_arrive(g_cons.at[rslot])

                plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                o_smem[wg_idx] = acc.astype(dtype)
                plgpu.commit_smem()
                plgpu.copy_smem_to_gmem(
                    o_smem.at[wg_idx], s_out(out_ref, row, pl.ds(q_seq_base, block_q), head)
                )

            lax.fori_loop(0, rows_per_cta, row_loop, None)
            plgpu.wait_smem_to_gmem(0)

        @pl.when(wg_idx == num_compute_wgs)
        def _mem():
            for kvi in range(kv_steps):
                kv_s = pl.ds(kvi * block_kv, block_kv)
                for w in range(num_compute_wgs):
                    plgpu.copy_gmem_to_smem(
                        bias_ref.at[head, pl.ds(q_base0 + w * block_q, block_q), kv_s],
                        b_smem.at[w, kvi],
                        b_bar.at[0],
                    )
            for ri in range(min(2, rows_per_cta)):
                for w in range(num_compute_wgs):
                    qs = pl.ds(q_base0 + w * block_q, block_q)
                    plgpu.copy_gmem_to_smem(
                        s_in(qkvg_ref, row_base + ri, qs, 0, head), q_smem.at[ri, w], q_bar.at[ri]
                    )
                    plgpu.copy_gmem_to_smem(
                        s_in(qkvg_ref, row_base + ri, qs, 3, head), g_smem.at[ri, w], g_bar.at[ri]
                    )
            total_steps = rows_per_cta * kv_steps
            for i in range(stages):
                ri, kvi = i // kv_steps, i % kv_steps
                kv_s = pl.ds(kvi * block_kv, block_kv)
                plgpu.copy_gmem_to_smem(
                    s_in(qkvg_ref, row_base + ri, kv_s, 1, head), k_smem.at[i], k_bar.at[i]
                )
                plgpu.copy_gmem_to_smem(
                    s_in(qkvg_ref, row_base + ri, kv_s, 2, head), v_smem.at[i], v_bar.at[i]
                )

            @pl.loop(0, total_steps - stages)
            def _sl(s):
                tma_s = s + stages
                slot = lax.rem(s, jnp.array(stages, s.dtype))
                ri = lax.div(tma_s, jnp.array(kv_steps, s.dtype))
                kvi = lax.rem(tma_s, jnp.array(kv_steps, s.dtype))
                kv_s = pl.ds(kvi * block_kv, block_kv)
                plgpu.barrier_wait(k_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    s_in(qkvg_ref, row_base + ri, kv_s, 1, head), k_smem.at[slot], k_bar.at[slot]
                )
                plgpu.barrier_wait(v_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    s_in(qkvg_ref, row_base + ri, kv_s, 2, head), v_smem.at[slot], v_bar.at[slot]
                )

                @pl.when((kvi == 0) & (ri >= 2))
                def _pref():
                    rslot = lax.rem(ri, jnp.array(2, ri.dtype))
                    plgpu.barrier_wait(q_cons.at[rslot])
                    plgpu.barrier_wait(g_cons.at[rslot])
                    for w in range(num_compute_wgs):
                        qs = pl.ds(q_base0 + w * block_q, block_q)
                        plgpu.copy_gmem_to_smem(
                            s_in(qkvg_ref, row_base + ri, qs, 0, head),
                            q_smem.at[rslot, w],
                            q_bar.at[rslot],
                        )
                        plgpu.copy_gmem_to_smem(
                            s_in(qkvg_ref, row_base + ri, qs, 3, head),
                            g_smem.at[rslot, w],
                            g_bar.at[rslot],
                        )

    def entry(qkvg_ref, bias_ref, out_ref):
        pl.run_scoped(
            lambda *args: kernel(qkvg_ref, bias_ref, out_ref, args),
            [
                plgpu.SMEM((2, num_compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((num_compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((2, num_compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM(
                    (num_compute_wgs, kv_steps, block_q, block_kv), dtype, transforms=b_transforms
                ),
            ],
            (
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs * kv_steps, num_barriers=1),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
                plgpu.Barrier(num_arrivals=num_compute_wgs, num_barriers=2),
            ),
            collective_axes="wg",
        )

    out_shape = (
        (seq_len, rows, num_heads, head_dim)
        if col_mode
        else (rows, seq_len, num_heads, head_dim)
    )
    grid = (num_heads, num_q_tiles, num_rg) if not col_mode else (num_rg, num_q_tiles, num_heads)
    gnames = ("head", "q_tile", "row_group") if not col_mode else ("row_group", "q_tile", "head")
    return plgpu.kernel(
        entry,
        out_type=jax.ShapeDtypeStruct(out_shape, dtype),
        grid=grid,
        grid_names=gnames,
        num_threads=num_compute_wgs + 1,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(approx_math=True),
    )(qkvg, bias_l2)


def _launch_tri_attn_qkvg_streaming(
    qkvg: jax.Array,
    bias_l2: jax.Array,
    *,
    col_mode: bool,
) -> jax.Array:
    """Streaming-bias Hopper Mosaic GPU TriangleAttention reading Q/K/V/G directly from
    `[A, B, 4, H, D]` for arbitrary `T` (multiple of 128, e.g. 640..1024+) and `D in {32, 64, 128}`."""
    if col_mode:
        seq_len, rows, _, num_heads, head_dim = qkvg.shape
    else:
        rows, seq_len, _, num_heads, head_dim = qkvg.shape
    dtype = qkvg.dtype
    block_q = 64
    block_kv = 64
    num_q_tiles = seq_len // (2 * block_q)
    kv_steps = seq_len // block_kv
    stages = 2
    scale_log2e = (head_dim**-0.5) * _LOG2E

    d_swizzle = plgpu.find_swizzle(min(64, head_dim) * jnp.dtype(dtype).itemsize * 8)
    d_transforms = (
        plgpu.TilingTransform((8, d_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(d_swizzle),
    )
    b_swizzle = plgpu.find_swizzle(block_kv * jnp.dtype(dtype).itemsize * 8)
    b_transforms = (
        plgpu.TilingTransform((8, b_swizzle // jnp.dtype(dtype).itemsize)),
        plgpu.SwizzleTransform(b_swizzle),
    )

    def s_in(ref, r_idx, seq_s, part, h_idx):
        return (
            ref.at[seq_s, r_idx, part, h_idx] if col_mode else ref.at[r_idx, seq_s, part, h_idx]
        )

    def s_out(ref, r_idx, seq_s, h_idx):
        return ref.at[seq_s, r_idx, h_idx] if col_mode else ref.at[r_idx, seq_s, h_idx]

    def kernel(qkvg_ref, bias_ref, out_ref, scoped):
        row = lax.axis_index("row")
        head = lax.axis_index("head")
        q_tile = lax.axis_index("q_tile")
        wg_idx = lax.axis_index("wg")

        qo_smem2, k_smem, v_smem, b_smem = scoped[0]
        k_bar, v_bar, b_bar, q_bar = scoped[1]
        k_cons, v_cons, b_cons = scoped[2]
        sched_bar = scoped[3]

        def sched():
            plgpu.barrier_arrive(sched_bar)
            plgpu.barrier_wait(sched_bar)

        @pl.when(wg_idx < 2)
        def _compute():
            plgpu.set_max_registers(232, action="increase")
            qo_smem = qo_smem2.at[wg_idx]
            q_seq_base = q_tile * (2 * block_q) + wg_idx * block_q

            plgpu.copy_gmem_to_smem(
                s_in(qkvg_ref, row, pl.ds(q_seq_base, block_q), 0, head), qo_smem, q_bar.at[wg_idx]
            )
            plgpu.barrier_wait(q_bar.at[wg_idx])

            m_i = plgpu.layout_cast(
                jnp.full((block_q,), -jnp.inf, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
            )
            l_i = plgpu.layout_cast(
                jnp.full((block_q,), 0.0, jnp.float32), plgpu.Layout.WGMMA.reduce(1)
            )
            acc = plgpu.layout_cast(
                jnp.full((block_q, head_dim), 0.0, jnp.float32), plgpu.Layout.WGMMA
            )

            plgpu.barrier_wait(k_bar.at[0])
            plgpu.barrier_wait(b_bar.at[0])
            pl.when(wg_idx == 1)(sched)

            def kv_loop(kv_step, carry):
                acc, m_i, l_i = carry
                slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))

                def c_qk(acc_ref):
                    plgpu.wgmma(acc_ref, qo_smem, k_smem.at[slot].transpose((1, 0)))
                    sched()
                    return acc_ref[...]

                qk = pl.run_scoped(c_qk, plgpu.ACC((block_q, block_kv), jnp.float32))
                plgpu.barrier_arrive(k_cons.at[slot])

                b_val = b_smem[slot, wg_idx].astype(jnp.float32)
                plgpu.barrier_arrive(b_cons.at[slot])
                qk = qk * scale_log2e + b_val

                m_ij = jnp.maximum(m_i, qk.max(axis=1))
                alpha = jnp.exp2(m_i - m_ij)
                m_i = m_ij
                p = jnp.exp2(qk - lax.broadcast_in_dim(m_ij, qk.shape, [0]))
                acc = acc * lax.broadcast_in_dim(alpha, acc.shape, [0])
                l_i = l_i * alpha + p.sum(axis=1)
                p16 = p.astype(dtype)

                acc, l_i, m_i, p16 = lax.optimization_barrier((acc, l_i, m_i, p16))
                plgpu.barrier_arrive(sched_bar)
                plgpu.barrier_wait(v_bar.at[slot])
                plgpu.barrier_wait(sched_bar)

                def c_pv(acc_ref):
                    plgpu.wgmma(acc_ref, p16, v_smem.at[slot])
                    next_step = kv_step + 1
                    next_slot = lax.rem(next_step, jnp.array(stages, kv_step.dtype))

                    @pl.when(next_step < kv_steps)
                    def _w():
                        plgpu.barrier_wait(k_bar.at[next_slot])
                        plgpu.barrier_wait(b_bar.at[next_slot])

                acc = pl.run_state(c_pv)(plgpu.ACC.init(acc))
                plgpu.barrier_arrive(v_cons.at[slot])
                return acc, m_i, l_i

            acc, m_i, l_i = lax.fori_loop(0, kv_steps, kv_loop, (acc, m_i, l_i))
            pl.when(wg_idx == 0)(sched)

            plgpu.copy_gmem_to_smem(
                s_in(qkvg_ref, row, pl.ds(q_seq_base, block_q), 3, head), qo_smem, q_bar.at[wg_idx]
            )
            acc = acc / lax.broadcast_in_dim(l_i, (block_q, head_dim), [0])
            plgpu.barrier_wait(q_bar.at[wg_idx])
            acc = acc * jax.nn.sigmoid(qo_smem[...].astype(jnp.float32))
            qo_smem[...] = acc.astype(dtype)
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(qo_smem, s_out(out_ref, row, pl.ds(q_seq_base, block_q), head))
            plgpu.wait_smem_to_gmem(0)

        @pl.when(wg_idx == 2)
        def _mem():
            plgpu.set_max_registers(40, action="decrease")
            q_base0 = q_tile * (2 * block_q)
            q_base1 = q_base0 + block_q
            for i in range(stages):
                kv_s = pl.ds(i * block_kv, block_kv)
                plgpu.copy_gmem_to_smem(s_in(qkvg_ref, row, kv_s, 1, head), k_smem.at[i], k_bar.at[i])
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base0, block_q), kv_s], b_smem.at[i, 0], b_bar.at[i]
                )
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base1, block_q), kv_s], b_smem.at[i, 1], b_bar.at[i]
                )
                plgpu.copy_gmem_to_smem(s_in(qkvg_ref, row, kv_s, 2, head), v_smem.at[i], v_bar.at[i])

            @pl.loop(0, kv_steps - stages)
            def _kv(kv_step):
                tma_step = kv_step + stages
                slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))
                kv_s = pl.ds(tma_step * block_kv, block_kv)
                plgpu.barrier_wait(k_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    s_in(qkvg_ref, row, kv_s, 1, head), k_smem.at[slot], k_bar.at[slot]
                )
                plgpu.barrier_wait(b_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base0, block_q), kv_s],
                    b_smem.at[slot, 0],
                    b_bar.at[slot],
                )
                plgpu.copy_gmem_to_smem(
                    bias_ref.at[head, pl.ds(q_base1, block_q), kv_s],
                    b_smem.at[slot, 1],
                    b_bar.at[slot],
                )
                plgpu.barrier_wait(v_cons.at[slot])
                plgpu.copy_gmem_to_smem(
                    s_in(qkvg_ref, row, kv_s, 2, head), v_smem.at[slot], v_bar.at[slot]
                )

    def entry(qkvg_ref, bias_ref, out_ref):
        compute_wgs = 2
        pl.run_scoped(
            lambda *args: kernel(qkvg_ref, bias_ref, out_ref, args),
            [
                plgpu.SMEM((compute_wgs, block_q, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
                plgpu.SMEM(
                    (stages, compute_wgs, block_q, block_kv), dtype, transforms=b_transforms
                ),
            ],
            (
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_barriers=stages),
                plgpu.Barrier(num_arrivals=2, num_barriers=stages),
                plgpu.Barrier(num_barriers=compute_wgs),
            ),
            (
                plgpu.Barrier(num_arrivals=compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=compute_wgs, num_barriers=stages),
                plgpu.Barrier(num_arrivals=compute_wgs, num_barriers=stages),
            ),
            plgpu.Barrier(num_arrivals=compute_wgs),
            collective_axes="wg",
        )

    out_shape = (
        (seq_len, rows, num_heads, head_dim)
        if col_mode
        else (rows, seq_len, num_heads, head_dim)
    )
    # Put `row` innermost so concurrent CTAs on SMs share the same `bias[head, q_tile]` in L2.
    return plgpu.kernel(
        entry,
        out_type=jax.ShapeDtypeStruct(out_shape, dtype),
        grid=(rows, num_q_tiles, num_heads),
        grid_names=("row", "q_tile", "head"),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(approx_math=True),
    )(qkvg, bias_l2)


def _launch_mgpu_tri_attn_qkvg(
    qkvg: Float[Array, "A B 4 H D"],
    bias: Float[Array, "H T T"],
    *,
    col_mode: bool = False,
    bias_is_log2e: bool = False,
) -> Float[Array, "A B H D"]:
    seq_axis = 0 if col_mode else 1
    row_axis = 1 if col_mode else 0
    seq_len = qkvg.shape[seq_axis]
    rows = qkvg.shape[row_axis]
    num_heads, head_dim = qkvg.shape[3], qkvg.shape[4]

    bias_l2 = (
        bias
        if bias_is_log2e
        else (jnp.maximum(bias.astype(jnp.float32), -1e9) * _LOG2E).astype(jnp.bfloat16)
    )
    seq_pad = -seq_len % _TRI_ATTN_SEQ_ALIGN
    t_pad = seq_len + seq_pad
    if seq_pad:
        pad_seq = (
            [(0, seq_pad), (0, 0), (0, 0), (0, 0), (0, 0)]
            if col_mode
            else [(0, 0), (0, seq_pad), (0, 0), (0, 0), (0, 0)]
        )
        qkvg = jnp.pad(qkvg, pad_seq)
        bias_l2 = jnp.pad(bias_l2, [(0, 0), (0, seq_pad), (0, 0)])
        bias_l2 = jnp.pad(
            bias_l2, [(0, 0), (0, 0), (0, seq_pad)], constant_values=jnp.bfloat16(-1e9)
        )

    use_pinned = (t_pad in (128, 256, 384, 512) and head_dim == 32) or (
        t_pad == 128 and head_dim == 64
    )
    if use_pinned:
        num_q_tiles = 1 if t_pad == 256 else t_pad // 128
        target_ctas = max(256, 2 * _num_sms())
        raw_rpc = max(2, min(16, (num_heads * num_q_tiles * rows) // target_ctas))
        rpc = max(2, min(16, 1 << (raw_rpc.bit_length() - 1)))
        row_pad = -rows % rpc
        if row_pad:
            pad_r = (
                [(0, 0), (0, row_pad), (0, 0), (0, 0), (0, 0)]
                if col_mode
                else [(0, row_pad), (0, 0), (0, 0), (0, 0), (0, 0)]
            )
            qkvg = jnp.pad(qkvg, pad_r)

        out = _launch_tri_attn_qkvg_pinned(qkvg, bias_l2, col_mode=col_mode, rows_per_cta=rpc)
        if row_pad:
            out = out[:, :rows] if col_mode else out[:rows]
    else:
        out = _launch_tri_attn_qkvg_streaming(qkvg, bias_l2, col_mode=col_mode)

    if seq_pad:
        out = out[:seq_len] if col_mode else out[:, :seq_len]
    return out


def _make_tri_attn_qkvg_op(col_mode: bool, bias_is_log2e: bool):
    @jax.custom_batching.custom_vmap
    def primal(qkvg, bias):
        return _launch_mgpu_tri_attn_qkvg(
            qkvg, bias, col_mode=col_mode, bias_is_log2e=bias_is_log2e
        )

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, qkvg, bias):
        b_q, b_b = in_batched
        q_b = qkvg if b_q else jnp.broadcast_to(qkvg, (axis_size, *qkvg.shape))
        b_arr = bias if b_b else jnp.broadcast_to(bias, (axis_size, *bias.shape))
        # Fold vmap axis into heads: [V, A, B, 4, H, D] -> [A, B, 4, V*H, D]
        q_f = jnp.moveaxis(q_b, 0, -3).reshape(*q_b.shape[1:4], -1, q_b.shape[-1])
        b_f = b_arr.reshape(-1, *b_arr.shape[-2:])
        out_f = primal(q_f, b_f)
        out = jnp.moveaxis(out_f.reshape(*out_f.shape[:2], axis_size, -1, out_f.shape[-1]), -3, 0)
        return out, True

    @jax.custom_vjp
    def wrapped(qkvg, bias):
        return primal(qkvg, bias)

    def fwd(qkvg, bias):
        return primal(qkvg, bias), (qkvg, bias)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(
            functools.partial(_ref_tri_attn_qkvg, col_mode=col_mode, bias_is_log2e=bias_is_log2e),
            *res,
        )
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


_MGPU_TRI_ATTN_QKVG_OPS = {
    (cm, l2): _make_tri_attn_qkvg_op(cm, l2)
    for cm in (False, True)
    for l2 in (False, True)
}


def can_use_mgpu_tri_attn_qkvg(qkvg: Array, bias: Array, *, col_mode: bool = False) -> bool:
    """Return True if fused-QKVG Hopper Mosaic GPU TriangleAttention handles these shapes."""
    if not is_supported():
        return False
    if qkvg.ndim != 5 or qkvg.shape[2] != 4:
        return False
    if qkvg.dtype != jnp.bfloat16 or bias.dtype != jnp.bfloat16:
        return False
    seq_len = qkvg.shape[0] if col_mode else qkvg.shape[1]
    rows = qkvg.shape[1] if col_mode else qkvg.shape[0]
    num_heads, head_dim = qkvg.shape[3], qkvg.shape[4]
    return (
        bias.shape == (num_heads, seq_len, seq_len)
        and head_dim in (32, 64, 128)
        and seq_len >= 64
        and rows >= 32
    )


def triangle_attention_qkvg(
    qkvg: Float[Array, "A B 4 H D"],
    bias: Float[Array, "H T T"],
    *,
    col_mode: bool = False,
    bias_is_log2e: bool = False,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "A B H D"]:
    """Compute fused gated triangle attention directly from fused `qkvg` (`[A, B, 4, H, D]`)."""
    if use_mosaic_gpu and can_use_mgpu_tri_attn_qkvg(qkvg, bias, col_mode=col_mode):
        return _MGPU_TRI_ATTN_QKVG_OPS[(col_mode, bias_is_log2e)](qkvg, bias)
    return _ref_tri_attn_qkvg(qkvg, bias, col_mode=col_mode, bias_is_log2e=bias_is_log2e)


# ---------------------------------------------------------------------------
# Fast Pallas Triton LayerNorm for large bf16 pair tensors (~2.52 TB/s on H100)
# ---------------------------------------------------------------------------


def _ref_layer_norm_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> Float[Array, "M C"]:
    dtype = x.dtype
    y = jax.nn.standardize(x.astype(jnp.float32), epsilon=eps, algorithm="stable")
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    return y.astype(dtype)


def _launch_triton_layer_norm_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> Float[Array, "M C"]:
    m, c = x.shape
    dtype = x.dtype
    block_m = 16 if c == 128 else 4
    m_pad = -m % block_m
    if m_pad:
        x = jnp.pad(x, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad
    w_f32 = None if weight is None else weight.astype(jnp.float32)
    b_f32 = None if bias is None else bias.astype(jnp.float32)

    def kernel(x_ref, w_ref, b_ref, out_ref):
        xv = x_ref[...].astype(jnp.float32)
        mean = jnp.sum(xv, axis=-1, keepdims=True) * (1.0 / c)
        d = xv - mean
        var = jnp.sum(d * d, axis=-1, keepdims=True) * (1.0 / c)
        y = d * lax.rsqrt(var + eps)
        if w_ref is not None:
            y = y * w_ref[...][None, :]
        if b_ref is not None:
            y = y + b_ref[...][None, :]
        out_ref[...] = y.astype(dtype)

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_padded, c), dtype),
        in_specs=[
            pl.BlockSpec((block_m, c), lambda i: (i, 0)),
            None if w_f32 is None else pl.BlockSpec((c,), lambda i: (0,)),
            None if b_f32 is None else pl.BlockSpec((c,), lambda i: (0,)),
        ],
        out_specs=pl.BlockSpec((block_m, c), lambda i: (i, 0)),
        grid=(m_padded // block_m,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(x, w_f32, b_f32)
    return out[:m] if m_pad else out


@functools.lru_cache(maxsize=16)
def _make_triton_ln_op(eps: float):
    @jax.custom_batching.custom_vmap
    def primal(x, weight, bias):
        return _launch_triton_layer_norm_2d(x, weight, bias, eps=eps)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x, weight, bias):
        b_x, b_w, b_b = in_batched
        if not (b_w or b_b):
            x_b = x if b_x else jnp.broadcast_to(x, (axis_size, *x.shape))
            m = x_b.shape[1]
            out = primal(x_b.reshape(axis_size * m, x_b.shape[2]), weight, bias)
            return out.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(functools.partial(_ref_layer_norm_2d, eps=eps), in_axes=in_axes)(
                x, weight, bias
            ),
            True,
        )

    @jax.custom_vjp
    def wrapped(x, weight, bias):
        return primal(x, weight, bias)

    def fwd(x, weight, bias):
        return primal(x, weight, bias), (x, weight, bias)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(functools.partial(_ref_layer_norm_2d, eps=eps), *res)
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


def can_use_triton_layer_norm(x: Array) -> bool:
    """Return True if the Pallas Triton LayerNorm kernel should be used for `x`."""
    if not (_HAS_TRITON and is_supported()):
        return False
    if x.dtype != jnp.bfloat16 or x.ndim < 2:
        return False
    c = x.shape[-1]
    m = x.size // c
    return c in (128, 256, 512, 1024) and m >= 16384


def layer_norm(
    x: Float[Array, "... C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> Float[Array, "... C"]:
    """Compute LayerNorm with Pallas Triton on large bf16 pair tensors and pure-JAX fallback."""
    if use_triton and can_use_triton_layer_norm(x):
        lead, c = x.shape[:-1], x.shape[-1]
        out = _make_triton_ln_op(float(eps))(x.reshape(-1, c), weight, bias)
        return out.reshape(*lead, c)
    dtype = x.dtype
    y = jax.nn.standardize(x.astype(jnp.float32), epsilon=eps, algorithm="stable")
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    return y.astype(dtype)


# ---------------------------------------------------------------------------
# Hopper (SM90) FP8 (float8_e4m3fn) Trunk Kernels:
#   - layer_norm_fp8: fused Triton LayerNorm -> (e4m3fn, row_scale_f32)
#   - gated_projection_fp8: warp-specialized Hopper FP8 WGMMA dual-projection
#   - fp8_matmul: cuBLASLt e4m3fn -> bfloat16 with row*col dynamic scaling
# ---------------------------------------------------------------------------

_E4M3_MAX = 448.0


def quantize_fp8_channel(weight: Float[Array, "... O K"]) -> tuple[Array, Float[Array, "... O"]]:
    """Quantize `weight` channel-wise (along axis `-1`) into `(float8_e4m3fn, float32 scale)`."""
    wf = weight.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(wf), axis=-1), jnp.float32(1e-12))
    scale = amax * (1.0 / _E4M3_MAX)
    wq = (wf / scale[..., None]).astype(jnp.float8_e4m3fn)
    return wq, scale


def fp8_matmul(
    x_q: Array,
    x_scale: Float[Array, "..."],
    w_q: Array,
    w_scale: Float[Array, " O"],
    bias: Float[Array, " O"] | None = None,
    *,
    out_dtype=jnp.bfloat16,
) -> Array:
    """Compute `(x_q @ w_q.T) * (x_scale * w_scale) + bias` using Hopper cuBLASLt FP8."""
    y = jnp.einsum("...i,oi->...o", x_q, w_q, preferred_element_type=jnp.bfloat16)
    y = y.astype(jnp.float32) * (x_scale[..., None] * w_scale)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(out_dtype)


def _ref_layer_norm_fp8_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> tuple[Array, Float[Array, " M"]]:
    y = jax.nn.standardize(x.astype(jnp.float32), epsilon=eps, algorithm="stable")
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1), jnp.float32(1e-12))
    scale = amax * (1.0 / _E4M3_MAX)
    return (y / scale[:, None]).astype(jnp.float8_e4m3fn), scale


def _launch_triton_layer_norm_fp8_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> tuple[Array, Float[Array, " M"]]:
    m, c = x.shape
    block_m = 16 if c == 128 else 4
    m_pad = -m % block_m
    if m_pad:
        x = jnp.pad(x, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad
    w_f32 = None if weight is None else weight.astype(jnp.float32)
    b_f32 = None if bias is None else bias.astype(jnp.float32)

    def kernel(x_ref, w_ref, b_ref, out_ref, scale_ref):
        xv = x_ref[...].astype(jnp.float32)
        mean = jnp.sum(xv, axis=-1, keepdims=True) * (1.0 / c)
        d = xv - mean
        var = jnp.sum(d * d, axis=-1, keepdims=True) * (1.0 / c)
        y = d * lax.rsqrt(var + eps)
        if w_ref is not None:
            y = y * w_ref[...][None, :]
        if b_ref is not None:
            y = y + b_ref[...][None, :]
        amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1), jnp.float32(1e-12))
        sc = amax * (1.0 / _E4M3_MAX)
        scale_ref[...] = sc
        out_ref[...] = (y / sc[:, None]).astype(jnp.float8_e4m3fn)

    yq, sc = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m_padded, c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((m_padded,), jnp.float32),
        ),
        in_specs=[
            pl.BlockSpec((block_m, c), lambda i: (i, 0)),
            None if w_f32 is None else pl.BlockSpec((c,), lambda i: (0,)),
            None if b_f32 is None else pl.BlockSpec((c,), lambda i: (0,)),
        ],
        out_specs=(
            pl.BlockSpec((block_m, c), lambda i: (i, 0)),
            pl.BlockSpec((block_m,), lambda i: (i,)),
        ),
        grid=(m_padded // block_m,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(x, w_f32, b_f32)
    return (yq[:m], sc[:m]) if m_pad else (yq, sc)


@functools.lru_cache(maxsize=16)
def _make_triton_ln_fp8_op(eps: float):
    @jax.custom_batching.custom_vmap
    def primal(x, weight, bias):
        return _launch_triton_layer_norm_fp8_2d(x, weight, bias, eps=eps)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x, weight, bias):
        b_x, b_w, b_b = in_batched
        if not (b_w or b_b):
            x_b = x if b_x else jnp.broadcast_to(x, (axis_size, *x.shape))
            m = x_b.shape[1]
            yq, sc = primal(x_b.reshape(axis_size * m, x_b.shape[2]), weight, bias)
            return (yq.reshape(axis_size, m, -1), sc.reshape(axis_size, m)), (True, True)
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(functools.partial(_ref_layer_norm_fp8_2d, eps=eps), in_axes=in_axes)(
                x, weight, bias
            ),
            (True, True),
        )

    return primal


def layer_norm_fp8(
    x: Float[Array, "... C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> tuple[Array, Float[Array, "..."]]:
    """Compute LayerNorm and row-wise `float8_e4m3fn` quantization in a single fused kernel."""
    lead, c = x.shape[:-1], x.shape[-1]
    if use_triton and can_use_triton_layer_norm(x):
        yq, sc = _make_triton_ln_fp8_op(float(eps))(x.reshape(-1, c), weight, bias)
        return yq.reshape(*lead, c), sc.reshape(*lead)
    yq, sc = _ref_layer_norm_fp8_2d(x.reshape(-1, c), weight, bias, eps=eps)
    return yq.reshape(*lead, c), sc.reshape(*lead)


def _ref_gated_fp8_2d(
    xa_q: Array,
    xsa: Float[Array, " M"],
    wa_q: Array,
    wsa: Float[Array, " N"],
    wb_q: Array,
    wsb: Float[Array, " N"],
    xb_q: Array | None,
    xsb: Float[Array, " M"] | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
) -> Float[Array, "M N"] | Float[Array, "N M"]:
    xb_eff = xa_q if xb_q is None else xb_q
    xsb_eff = xsa if xsb is None else xsb
    a = jnp.einsum("mk,nk->mn", xa_q, wa_q, preferred_element_type=jnp.float32) * (
        xsa[:, None] * wsa[None, :]
    )
    b = jnp.einsum("mk,nk->mn", xb_eff, wb_q, preferred_element_type=jnp.float32) * (
        xsb_eff[:, None] * wsb[None, :]
    )
    if ba is not None:
        a = a + ba.astype(jnp.float32)
    if bb is not None:
        b = b + bb.astype(jnp.float32)
    out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
    if mask is not None:
        out = out * mask[:, None].astype(jnp.float32)
    if residual is not None:
        out = residual.astype(jnp.float32) + out
    out = out.astype(jnp.bfloat16)
    return out.T if channel_major else out


def _launch_mgpu_gated_fp8_2d(
    xa_q: Array,
    xsa: Float[Array, " M"],
    wa_q: Array,
    wsa: Float[Array, " N"],
    wb_q: Array,
    wsb: Float[Array, " N"],
    xb_q: Array | None,
    xsb: Float[Array, " M"] | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
) -> Float[Array, "M N"] | Float[Array, "N M"]:
    m, k = xa_q.shape
    n, _ = wa_q.shape
    out_dtype = jnp.bfloat16
    xsa_f32 = xsa.astype(jnp.float32)
    xsb_f32 = None if xsb is None else xsb.astype(jnp.float32)
    wsa_f32 = wsa.astype(jnp.float32)
    wsb_f32 = wsb.astype(jnp.float32)
    ba_f32 = None if ba is None else ba.astype(jnp.float32)
    bb_f32 = None if bb is None else bb.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)

    m_pad = -m % _CTA_TILE_M
    if m_pad:
        xa_q = jnp.pad(xa_q, [(0, m_pad), (0, 0)])
        xsa_f32 = jnp.pad(xsa_f32, [(0, m_pad)])
        if xb_q is not None:
            xb_q = jnp.pad(xb_q, [(0, m_pad), (0, 0)])
        if xsb_f32 is not None:
            xsb_f32 = jnp.pad(xsb_f32, [(0, m_pad)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if residual is not None:
            residual = jnp.pad(residual, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad

    tile_k = 128 if (k >= 256 and k % 128 == 0) else 64
    tile_n = 128 if (n % 128 == 0 and n >= 512) else 64
    dual_in = xb_q is not None
    m_iters = m_padded // _CTA_TILE_M
    n_iters = n // tile_n
    k_iters = k // tile_k
    max_concurrent_steps = min(2 if dual_in else 3, k_iters)

    swizzle = plgpu.find_swizzle(tile_k * 8)  # float8_e4m3fn is 1 byte
    transforms = (plgpu.TilingTransform((8, swizzle)), plgpu.SwizzleTransform(swizzle))

    epi_tile_m = _TILE_M
    epi_tile_n = min(64, tile_n)
    num_out_slots = tile_n // epi_tile_n
    out_minor = epi_tile_m if channel_major else epi_tile_n
    out_swizzle = plgpu.find_swizzle(out_minor * jnp.dtype(out_dtype).itemsize * 8)
    out_swizzle_elems = out_swizzle // jnp.dtype(out_dtype).itemsize
    out_transforms = (
        plgpu.TilingTransform((8, out_swizzle_elems)),
        plgpu.SwizzleTransform(out_swizzle),
    )
    out_smem_shape = (
        (2, num_out_slots, epi_tile_n, epi_tile_m)
        if channel_major
        else (2, num_out_slots, epi_tile_m, epi_tile_n)
    )
    out_shape = (n, m_padded) if channel_major else (m_padded, n)

    def kernel_body(
        xa_gmem,
        xsa_gmem,
        wa_gmem,
        wsa_gmem,
        wb_gmem,
        wsb_gmem,
        xb_gmem,
        xsb_gmem,
        ba_gmem,
        bb_gmem,
        mask_gmem,
        res_gmem,
        out_gmem,
    ):
        in_specs = [
            plgpu.BlockSpec(
                (_CTA_TILE_M, tile_k), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
            plgpu.BlockSpec(
                (tile_n, tile_k), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
            plgpu.BlockSpec(
                (tile_n, tile_k), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
        ]
        if dual_in:
            in_specs.append(
                plgpu.BlockSpec(
                    (_CTA_TILE_M, tile_k),
                    lambda ki: (0, ki),
                    transforms=transforms,
                    memory_space=plgpu.SMEM,
                )
            )

        def get_pipeline(pipeline_body, compute_context):
            return plgpu.emit_pipeline_warp_specialized(
                pipeline_body,
                grid=(k_iters,),
                memory_registers=40,
                in_specs=in_specs,
                wg_axis="wg",
                num_compute_wgs=2,
                max_concurrent_steps=max_concurrent_steps,
                compute_context=compute_context,
            )

        ignore = lambda *_, **__: None
        alloc_args = (xa_gmem, wa_gmem, wb_gmem, xb_gmem) if dual_in else (xa_gmem, wa_gmem, wb_gmem)

        @functools.partial(
            pl.run_scoped,
            pipeline_allocs=get_pipeline(ignore, ignore).get_allocations(*alloc_args),
            out_smem=plgpu.SMEM(out_smem_shape, out_dtype, transforms=out_transforms),
            res_barrier=(
                None if res_gmem is None else plgpu.Barrier(num_barriers=2 * num_out_slots)
            ),
            collective_axes="wg",
        )
        def _scope(pipeline_allocs, out_smem, res_barrier):
            wg_idx = lax.axis_index("wg")
            wg_m_slice = pl.ds(wg_idx * _TILE_M, _TILE_M)

            @plgpu.nd_loop((m_iters * n_iters,), collective_axes="grid")
            def _mn_loop(loop_info: plgpu.NDLoopInfo):
                (lin_idx,) = loop_info.index
                m_idx, n_idx = plgpu.planar_snake(lin_idx, (m_iters, n_iters), 1, 8)
                cta_m_slice = pl.ds(m_idx * _CTA_TILE_M, _CTA_TILE_M)
                cta_n_slice = pl.ds(n_idx * tile_n, tile_n)
                wg_m_global = pl.ds(m_idx * _CTA_TILE_M + wg_idx * _TILE_M, _TILE_M)

                def compute_context(eval_pipeline):
                    @functools.partial(
                        pl.run_scoped,
                        acc_a=plgpu.ACC((_TILE_M, tile_n), jnp.float32),
                        acc_b=plgpu.ACC((_TILE_M, tile_n), jnp.float32),
                    )
                    def _acc_scope(acc_a, acc_b):
                        eval_pipeline((acc_a, acc_b))
                        a = acc_a[...]
                        b = acc_b[...]
                        if res_gmem is not None:
                            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                plgpu.copy_gmem_to_smem(
                                    res_gmem.at[cta_m_slice, cta_n_slice].at[
                                        wg_m_slice, epi_n_slice
                                    ],
                                    out_smem.at[wg_idx, epi_ni],
                                    res_barrier.at[wg_idx * num_out_slots + epi_ni],
                                )
                        xsa_v = plgpu.load(
                            xsa_gmem.at[wg_m_global], layout=plgpu.Layout.WGMMA.reduce((1,))
                        )
                        wsa_v = plgpu.load(
                            wsa_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                        )
                        wsb_v = plgpu.load(
                            wsb_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                        )
                        a = (
                            a
                            * lax.broadcast_in_dim(xsa_v, (_TILE_M, tile_n), (0,))
                            * lax.broadcast_in_dim(wsa_v, (_TILE_M, tile_n), (1,))
                        )
                        xsb_v = (
                            plgpu.load(
                                xsb_gmem.at[wg_m_global], layout=plgpu.Layout.WGMMA.reduce((1,))
                            )
                            if dual_in
                            else xsa_v
                        )
                        b = (
                            b
                            * lax.broadcast_in_dim(xsb_v, (_TILE_M, tile_n), (0,))
                            * lax.broadcast_in_dim(wsb_v, (_TILE_M, tile_n), (1,))
                        )
                        if ba_gmem is not None:
                            ba_v = plgpu.load(
                                ba_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            a = a + lax.broadcast_in_dim(ba_v, (_TILE_M, tile_n), (1,))
                        if bb_gmem is not None:
                            bb_v = plgpu.load(
                                bb_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            b = b + lax.broadcast_in_dim(bb_v, (_TILE_M, tile_n), (1,))
                        out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
                        if mask_gmem is not None:
                            mv = plgpu.load(
                                mask_gmem.at[wg_m_global], layout=plgpu.Layout.WGMMA.reduce((1,))
                            )
                            out = out * lax.broadcast_in_dim(mv, (_TILE_M, tile_n), (0,))

                        if res_gmem is None:
                            out = out.astype(out_dtype)
                            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                if channel_major:
                                    out_smem.at[wg_idx, epi_ni].T[...] = out[:, epi_n_slice]
                                    plgpu.commit_smem()
                                    plgpu.copy_smem_to_gmem(
                                        out_smem.at[wg_idx, epi_ni],
                                        out_gmem.at[cta_n_slice, cta_m_slice].at[
                                            epi_n_slice, wg_m_slice
                                        ],
                                    )
                                else:
                                    out_smem[wg_idx, epi_ni] = out[:, epi_n_slice]
                                    plgpu.commit_smem()
                                    plgpu.copy_smem_to_gmem(
                                        out_smem.at[wg_idx, epi_ni],
                                        out_gmem.at[cta_m_slice, cta_n_slice].at[
                                            wg_m_slice, epi_n_slice
                                        ],
                                    )
                        else:
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                plgpu.barrier_wait(res_barrier.at[wg_idx * num_out_slots + epi_ni])
                                res_val = out_smem[wg_idx, epi_ni].astype(jnp.float32)
                                out_smem[wg_idx, epi_ni] = (res_val + out[:, epi_n_slice]).astype(
                                    out_dtype
                                )
                                plgpu.commit_smem()
                                plgpu.copy_smem_to_gmem(
                                    out_smem.at[wg_idx, epi_ni],
                                    out_gmem.at[cta_m_slice, cta_n_slice].at[
                                        wg_m_slice, epi_n_slice
                                    ],
                                )

                if dual_in:

                    def mma_body(idxs, xa_smem, wa_smem, wb_smem, xb_smem, accs):
                        acc_a, acc_b = accs
                        plgpu.wgmma(acc_a, xa_smem.at[wg_m_slice], wa_smem.T)
                        plgpu.wgmma(acc_b, xb_smem.at[wg_m_slice], wb_smem.T)
                        plgpu.wgmma_wait(0)
                        return acc_a, acc_b

                    get_pipeline(mma_body, compute_context)(
                        xa_gmem.at[cta_m_slice, :],
                        wa_gmem.at[cta_n_slice, :],
                        wb_gmem.at[cta_n_slice, :],
                        xb_gmem.at[cta_m_slice, :],
                        allocations=pipeline_allocs,
                    )
                else:

                    def mma_body(idxs, xa_smem, wa_smem, wb_smem, accs):
                        acc_a, acc_b = accs
                        plgpu.wgmma(acc_a, xa_smem.at[wg_m_slice], wa_smem.T)
                        plgpu.wgmma(acc_b, xa_smem.at[wg_m_slice], wb_smem.T)
                        plgpu.wgmma_wait(0)
                        return acc_a, acc_b

                    get_pipeline(mma_body, compute_context)(
                        xa_gmem.at[cta_m_slice, :],
                        wa_gmem.at[cta_n_slice, :],
                        wb_gmem.at[cta_n_slice, :],
                        allocations=pipeline_allocs,
                    )

        plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    f = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct(out_shape, out_dtype),
        grid=(_num_sms(),),
        grid_names=("grid",),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
    )
    out = f(
        xa_q,
        xsa_f32,
        wa_q,
        wsa_f32,
        wb_q,
        wsb_f32,
        xb_q,
        xsb_f32,
        ba_f32,
        bb_f32,
        mask_f32,
        residual,
    )
    if m_pad:
        return out[:, :m] if channel_major else out[:m]
    return out


def _make_fp8_vmap_and_vjp(mode: Literal["silu", "sigmoid"], channel_major: bool):
    @jax.custom_batching.custom_vmap
    def primal(xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual):
        return _launch_mgpu_gated_fp8_2d(
            xa_q,
            xsa,
            wa_q,
            wsa,
            wb_q,
            wsb,
            xb_q,
            xsb,
            ba,
            bb,
            mask,
            residual,
            mode=mode,
            channel_major=channel_major,
        )

    @primal.def_vmap
    def primal_vmap(
        axis_size, in_batched, xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual
    ):
        b_xa, b_xsa, b_wa, b_wsa, b_wb, b_wsb, b_xb, b_xsb, b_ba, b_bb, b_m, b_r = in_batched
        if not (b_wa or b_wsa or b_wb or b_wsb or b_ba or b_bb):
            bcast = lambda a, b: None if a is None else (a if b else jnp.broadcast_to(a, (axis_size, *a.shape)))
            xa_b = bcast(xa_q, b_xa)
            xsa_b = bcast(xsa, b_xsa)
            m = xa_b.shape[1]
            xb_b = bcast(xb_q, b_xb)
            xsb_b = bcast(xsb, b_xsb)
            m_b = bcast(mask, b_m)
            r_b = bcast(residual, b_r)
            out = primal(
                xa_b.reshape(axis_size * m, xa_b.shape[2]),
                xsa_b.reshape(axis_size * m),
                wa_q,
                wsa,
                wb_q,
                wsb,
                None if xb_b is None else xb_b.reshape(axis_size * m, xb_b.shape[2]),
                None if xsb_b is None else xsb_b.reshape(axis_size * m),
                ba,
                bb,
                None if m_b is None else m_b.reshape(axis_size * m),
                None if r_b is None else r_b.reshape(axis_size * m, r_b.shape[2]),
            )
            if channel_major:
                return out.reshape(out.shape[0], axis_size, m).swapaxes(0, 1), True
            return out.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(
                functools.partial(_ref_gated_fp8_2d, mode=mode, channel_major=channel_major),
                in_axes=in_axes,
            )(xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual),
            True,
        )

    return primal


_MGPU_GATED_FP8_OPS = {
    (mode, cm): _make_fp8_vmap_and_vjp(mode, cm)
    for mode in ("silu", "sigmoid")
    for cm in (False, True)
}


def can_use_mgpu_fp8(
    xa_q: Array,
    wa_q: Array,
    wb_q: Array,
    *,
    xb_q: Array | None = None,
    residual: Array | None = None,
    channel_major: bool = False,
) -> bool:
    """Return True if the Hopper FP8 Mosaic GPU `gated_projection_fp8` handles these shapes."""
    if not is_supported():
        return False
    if xa_q.dtype != jnp.float8_e4m3fn or wa_q.dtype != jnp.float8_e4m3fn or wb_q.dtype != jnp.float8_e4m3fn:
        return False
    if xa_q.ndim < 2 or wa_q.ndim != 2 or wb_q.ndim != 2 or wa_q.shape != wb_q.shape:
        return False
    if xb_q is not None and (xb_q.shape != xa_q.shape or xb_q.dtype != jnp.float8_e4m3fn):
        return False
    if channel_major and residual is not None:
        return False
    n, k = wa_q.shape
    if residual is not None and (
        residual.shape != (*xa_q.shape[:-1], n) or residual.dtype != jnp.bfloat16
    ):
        return False
    m = xa_q.size // k
    return m >= _MIN_ROWS and k >= _MIN_K and k % 64 == 0 and n % 64 == 0 and xa_q.shape[-1] == k


def gated_projection_fp8(
    xa_q: Array,
    xsa: Float[Array, "..."],
    wa_q: Array,
    wsa: Float[Array, " N"],
    wb_q: Array,
    wsb: Float[Array, " N"],
    *,
    xb_q: Array | None = None,
    xsb: Float[Array, "..."] | None = None,
    ba: Float[Array, " N"] | None = None,
    bb: Float[Array, " N"] | None = None,
    mask: Bool[Array, "..."] | Float[Array, "..."] | None = None,
    residual: Float[Array, "... N"] | None = None,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "... N"] | Float[Array, "N ..."]:
    """Compute fused gated dual linear projection from `float8_e4m3fn` inputs + row/col scales."""
    lead, k = xa_q.shape[:-1], xa_q.shape[-1]
    n = wa_q.shape[0]
    m = xa_q.size // k
    xa_2d = xa_q.reshape(m, k)
    xsa_1d = xsa.reshape(m)
    xb_2d = None if xb_q is None else xb_q.reshape(m, xb_q.shape[-1])
    xsb_1d = None if xsb is None else xsb.reshape(m)
    mask_1d = None if mask is None else mask.reshape(m).astype(jnp.float32)
    res_2d = None if residual is None else residual.reshape(m, n)

    if use_mosaic_gpu and can_use_mgpu_fp8(
        xa_q, wa_q, wb_q, xb_q=xb_q, residual=residual, channel_major=channel_major
    ):
        out = _MGPU_GATED_FP8_OPS[(mode, channel_major)](
            xa_2d, xsa_1d, wa_q, wsa, wb_q, wsb, xb_2d, xsb_1d, ba, bb, mask_1d, res_2d
        )
    else:
        out = _ref_gated_fp8_2d(
            xa_2d,
            xsa_1d,
            wa_q,
            wsa,
            wb_q,
            wsb,
            xb_2d,
            xsb_1d,
            ba,
            bb,
            mask_1d,
            res_2d,
            mode=mode,
            channel_major=channel_major,
        )
    return out.reshape(n, *lead) if channel_major else out.reshape(*lead, n)
