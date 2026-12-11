"""Hopper (SM90) Mosaic GPU fused gated dual-projection kernels (BF16 and FP8).

Unifies `gated_projection` (BF16) and `gated_projection_fp8` (float8_e4m3fn) over a single
warp-specialized TMA + WGMMA kernel supporting:
- `mode="silu"`: `silu(xa @ wa.T + ba) * (xb @ wb.T + bb)`
- `mode="sigmoid"`: `(xa @ wa.T + ba) * sigmoid(xb @ wb.T + bb)`
- Optional `mask`, TMA-prefetched `residual` add, and `channel_major=True` output transpose.
"""

import functools
from typing import Literal

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Bool, Float

from jfold.kernels.common import is_blackwell, is_mosaic_gpu, num_sms, pl, plgpu

_MIN_ROWS = 4096  # Below this, XLA/cuBLAS beats launching persistent Hopper CTAs.
_TILE_M = 64  # Per compute warpgroup; 2 compute warpgroups -> 128 rows per CTA.
_CTA_TILE_M = _TILE_M * 2
_MIN_K = 128  # Warp-specialized pipeline requires k_iters >= 2.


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


def _launch_gated_2d(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    xsa: Float[Array, " M"] | None = None,
    wsa: Float[Array, " N"] | None = None,
    wsb: Float[Array, " N"] | None = None,
    xsb: Float[Array, " M"] | None = None,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
) -> Float[Array, "M N"] | Float[Array, "N M"]:
    fp8 = xsa is not None
    m, k = xa.shape
    n, _ = wa.shape
    out_dtype = jnp.bfloat16 if fp8 else xa.dtype
    if not fp8:
        wa = wa.astype(out_dtype)
        wb = wb.astype(out_dtype)
    xsa_f32 = None if xsa is None else xsa.astype(jnp.float32)
    xsb_f32 = None if xsb is None else xsb.astype(jnp.float32)
    wsa_f32 = None if wsa is None else wsa.astype(jnp.float32)
    wsb_f32 = None if wsb is None else wsb.astype(jnp.float32)
    ba_f32 = None if ba is None else ba.astype(jnp.float32)
    bb_f32 = None if bb is None else bb.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)

    m_pad = -m % _CTA_TILE_M
    if m_pad:
        xa = jnp.pad(xa, [(0, m_pad), (0, 0)])
        if xsa_f32 is not None:
            xsa_f32 = jnp.pad(xsa_f32, [(0, m_pad)])
        if xb is not None:
            xb = jnp.pad(xb, [(0, m_pad), (0, 0)])
        if xsb_f32 is not None:
            xsb_f32 = jnp.pad(xsb_f32, [(0, m_pad)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if residual is not None:
            residual = jnp.pad(residual, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad

    tile_k = (128 if (k >= 256 and k % 128 == 0) else 64) if fp8 else 64
    tile_n = 128 if (n % 128 == 0 and n >= 512) else 64
    dual_in = xb is not None
    m_iters = m_padded // _CTA_TILE_M
    n_iters = n // tile_n
    k_iters = k // tile_k
    max_concurrent_steps = min(2 if dual_in else 3, k_iters)

    in_elem_bytes = jnp.dtype(xa.dtype).itemsize
    swizzle = plgpu.find_swizzle(tile_k * in_elem_bytes * 8)
    transforms = (
        plgpu.TilingTransform((8, swizzle // in_elem_bytes)),
        plgpu.SwizzleTransform(swizzle),
    )

    epi_tile_m = _TILE_M
    epi_tile_n = min(64, tile_n)
    num_out_slots = tile_n // epi_tile_n
    out_elem_bytes = jnp.dtype(out_dtype).itemsize
    out_minor = epi_tile_m if channel_major else epi_tile_n
    out_swizzle = plgpu.find_swizzle(out_minor * out_elem_bytes * 8)
    out_transforms = (
        plgpu.TilingTransform((8, out_swizzle // out_elem_bytes)),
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
        wa_gmem,
        wb_gmem,
        xb_gmem,
        xsa_gmem,
        wsa_gmem,
        wsb_gmem,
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
                        if xsa_gmem is not None:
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
                                    xsb_gmem.at[wg_m_global],
                                    layout=plgpu.Layout.WGMMA.reduce((1,)),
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

    out = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct(out_shape, out_dtype),
        grid=(num_sms(),),
        grid_names=("grid",),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
    )(
        xa,
        wa,
        wb,
        xb,
        xsa_f32,
        wsa_f32,
        wsb_f32,
        xsb_f32,
        ba_f32,
        bb_f32,
        mask_f32,
        residual,
    )
    if m_pad:
        return out[:, :m] if channel_major else out[:m]
    return out


def _launch_blackwell_gated_2d(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    xsa: Float[Array, " M"] | None = None,
    wsa: Float[Array, " N"] | None = None,
    wsb: Float[Array, " N"] | None = None,
    xsb: Float[Array, " M"] | None = None,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
) -> Float[Array, "M N"] | Float[Array, "N M"]:
    """Blackwell (SM100) `tcgen05_mma` + `TMEM` fused gated dual-projection (BF16 and FP8)."""
    fp8 = xsa is not None
    m, k = xa.shape
    n, _ = wa.shape
    out_dtype = jnp.bfloat16 if fp8 else xa.dtype
    if not fp8:
        wa = wa.astype(out_dtype)
        wb = wb.astype(out_dtype)
    xsa_f32 = None if xsa is None else xsa.astype(jnp.float32)
    xsb_f32 = None if xsb is None else xsb.astype(jnp.float32)
    wsa_f32 = None if wsa is None else wsa.astype(jnp.float32)
    wsb_f32 = None if wsb is None else wsb.astype(jnp.float32)
    ba_f32 = None if ba is None else ba.astype(jnp.float32)
    bb_f32 = None if bb is None else bb.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)

    tile_m = 128
    tile_n = 128 if (n % 128 == 0 and n >= 256) else 64
    tile_k = (128 if (k >= 256 and k % 128 == 0) else 64) if fp8 else 64
    epi_tile_n = 64

    m_pad = -m % tile_m
    if m_pad:
        xa = jnp.pad(xa, [(0, m_pad), (0, 0)])
        if xsa_f32 is not None:
            xsa_f32 = jnp.pad(xsa_f32, [(0, m_pad)])
        if xb is not None:
            xb = jnp.pad(xb, [(0, m_pad), (0, 0)])
        if xsb_f32 is not None:
            xsb_f32 = jnp.pad(xsb_f32, [(0, m_pad)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if residual is not None:
            residual = jnp.pad(residual, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad

    dual_in = xb is not None
    m_iters = m_padded // tile_m
    n_iters = n // tile_n
    k_iters = k // tile_k
    max_concurrent_steps = min(2 if dual_in else 3, k_iters)

    in_elem_bytes = jnp.dtype(xa.dtype).itemsize
    swizzle = plgpu.find_swizzle(tile_k * in_elem_bytes * 8)
    transforms = (
        plgpu.TilingTransform((8, swizzle // in_elem_bytes)),
        plgpu.SwizzleTransform(swizzle),
    )

    out_elem_bytes = jnp.dtype(out_dtype).itemsize
    out_minor = tile_m if channel_major else epi_tile_n
    out_swizzle = plgpu.find_swizzle(out_minor * out_elem_bytes * 8)
    out_transforms = (
        plgpu.TilingTransform((8, out_swizzle // out_elem_bytes)),
        plgpu.SwizzleTransform(out_swizzle),
    )
    out_smem_shape = (2, epi_tile_n, tile_m) if channel_major else (2, tile_m, epi_tile_n)
    out_shape = (n, m_padded) if channel_major else (m_padded, n)
    num_epi_steps = tile_n // epi_tile_n

    TMA_WARP = 0
    MMA_WARP = 1
    COMPUTE_WG = 0
    STORE_WG = 1

    def kernel_body(
        xa_gmem,
        wa_gmem,
        wb_gmem,
        xb_gmem,
        xsa_gmem,
        wsa_gmem,
        wsb_gmem,
        xsb_gmem,
        ba_gmem,
        bb_gmem,
        mask_gmem,
        res_gmem,
        out_gmem,
        xa_smem,
        wa_smem,
        wb_smem,
        xb_smem,
        acc_tmem,
        out_smem,
        ab_tma_barrier,
        store_done_barrier,
        mma_done_barrier,
        consumed_barrier,
        res_barrier,
    ):
        wg_idx = lax.axis_index("wg")

        @plgpu.dynamic_scheduling_loop(grid_names=("mn_linear",), thread_axis="wg")
        def mn_loop(loop_info: plgpu.NDLoopInfo):
            (lin_idx,) = loop_info.index
            local_index = loop_info.local_index
            m_idx, n_idx = plgpu.planar_snake(lin_idx, (m_iters, n_iters), 1, 8)
            cta_m_slice = pl.ds(m_idx * tile_m, tile_m)
            cta_n_slice = pl.ds(n_idx * tile_n, tile_n)
            acc_slot = lax.rem(local_index, jnp.int32(2))

            @pl.when(wg_idx == COMPUTE_WG)
            def _compute_wg():
                @plgpu.warp_map
                def _per_warp(warp_id):
                    @pl.when(warp_id == TMA_WARP)
                    def _memory():
                        def _k_tma(ki, _):
                            slice_k = pl.ds(ki * tile_k, tile_k)
                            slot = lax.rem(ki, max_concurrent_steps)

                            @pl.when(jnp.logical_or(ki >= max_concurrent_steps, local_index > 0))
                            def _wait_cons():
                                plgpu.barrier_wait(consumed_barrier.at[slot])

                            plgpu.copy_gmem_to_smem(
                                xa_gmem.at[cta_m_slice, slice_k],
                                xa_smem.at[slot],
                                ab_tma_barrier.at[slot],
                            )
                            plgpu.copy_gmem_to_smem(
                                wa_gmem.at[cta_n_slice, slice_k],
                                wa_smem.at[slot],
                                ab_tma_barrier.at[slot],
                            )
                            plgpu.copy_gmem_to_smem(
                                wb_gmem.at[cta_n_slice, slice_k],
                                wb_smem.at[slot],
                                ab_tma_barrier.at[slot],
                            )
                            if dual_in:
                                plgpu.copy_gmem_to_smem(
                                    xb_gmem.at[cta_m_slice, slice_k],
                                    xb_smem.at[slot],
                                    ab_tma_barrier.at[slot],
                                )

                        lax.fori_loop(0, k_iters, _k_tma, None)

                    @pl.when(jnp.logical_and(warp_id == MMA_WARP, local_index > 1))
                    def _wait_store():
                        plgpu.barrier_wait(store_done_barrier.at[acc_slot])

                    @pl.when(warp_id == MMA_WARP)
                    def _mma():
                        acc_a_slice = acc_tmem.at[:, pl.ds(acc_slot * (2 * tile_n), tile_n)]
                        acc_b_slice = acc_tmem.at[
                            :, pl.ds(acc_slot * (2 * tile_n) + tile_n, tile_n)
                        ]

                        def _k_mma(ki, _):
                            slot = lax.rem(ki, max_concurrent_steps)
                            plgpu.barrier_wait(ab_tma_barrier.at[slot])
                            plgpu.tcgen05_mma(
                                acc_a_slice,
                                xa_smem.at[slot],
                                wa_smem.at[slot].T,
                                accumulate=(ki > 0),
                            )
                            xb_src = xb_smem.at[slot] if dual_in else xa_smem.at[slot]
                            plgpu.tcgen05_mma(
                                acc_b_slice,
                                xb_src,
                                wb_smem.at[slot].T,
                                consumed_barrier.at[slot],
                                accumulate=(ki > 0),
                            )

                            @pl.when(ki >= k_iters - 1)
                            def _done():
                                plgpu.tcgen05_commit_arrive(mma_done_barrier.at[acc_slot])

                        lax.fori_loop(0, k_iters, _k_mma, None)

            @pl.when(wg_idx == STORE_WG)
            def _store_wg():
                plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                plgpu.barrier_wait(mma_done_barrier.at[acc_slot])
                acc_a_slot = acc_tmem.at[:, pl.ds(acc_slot * (2 * tile_n), tile_n)]
                acc_b_slot = acc_tmem.at[:, pl.ds(acc_slot * (2 * tile_n) + tile_n, tile_n)]

                xsa_v = (
                    plgpu.load(
                        xsa_gmem.at[cta_m_slice], layout=plgpu.Layout.TCGEN05.reduce((1,))
                    )
                    if xsa_gmem is not None
                    else None
                )
                xsb_v = (
                    (
                        plgpu.load(
                            xsb_gmem.at[cta_m_slice], layout=plgpu.Layout.TCGEN05.reduce((1,))
                        )
                        if dual_in
                        else xsa_v
                    )
                    if xsa_gmem is not None
                    else None
                )
                mv = (
                    plgpu.load(
                        mask_gmem.at[cta_m_slice], layout=plgpu.Layout.TCGEN05.reduce((1,))
                    )
                    if mask_gmem is not None
                    else None
                )

                for ni in range(num_epi_steps):
                    ni_col_slice = pl.ds(ni * epi_tile_n, epi_tile_n)
                    epi_n_global = pl.ds(n_idx * tile_n + ni * epi_tile_n, epi_tile_n)
                    smem_slot = ni % 2

                    if res_gmem is not None:
                        plgpu.copy_gmem_to_smem(
                            res_gmem.at[cta_m_slice, epi_n_global],
                            out_smem.at[smem_slot],
                            res_barrier.at[smem_slot],
                        )

                    a = plgpu.async_load_tmem(
                        acc_a_slot.at[:, ni_col_slice], layout=plgpu.Layout.TCGEN05
                    )
                    b = plgpu.async_load_tmem(
                        acc_b_slot.at[:, ni_col_slice], layout=plgpu.Layout.TCGEN05
                    )

                    if xsa_gmem is not None:
                        wsa_v = plgpu.load(
                            wsa_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        wsb_v = plgpu.load(
                            wsb_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        a = (
                            a
                            * lax.broadcast_in_dim(xsa_v, (tile_m, epi_tile_n), (0,))
                            * lax.broadcast_in_dim(wsa_v, (tile_m, epi_tile_n), (1,))
                        )
                        b = (
                            b
                            * lax.broadcast_in_dim(xsb_v, (tile_m, epi_tile_n), (0,))
                            * lax.broadcast_in_dim(wsb_v, (tile_m, epi_tile_n), (1,))
                        )
                    if ba_gmem is not None:
                        ba_v = plgpu.load(
                            ba_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        a = a + lax.broadcast_in_dim(ba_v, (tile_m, epi_tile_n), (1,))
                    if bb_gmem is not None:
                        bb_v = plgpu.load(
                            bb_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        b = b + lax.broadcast_in_dim(bb_v, (tile_m, epi_tile_n), (1,))

                    out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
                    if mv is not None:
                        out = out * lax.broadcast_in_dim(mv, (tile_m, epi_tile_n), (0,))

                    if res_gmem is None:
                        out_cast = out.astype(out_dtype)
                        if channel_major:
                            out_smem.at[smem_slot].T[...] = out_cast
                            plgpu.commit_smem()
                            plgpu.copy_smem_to_gmem(
                                out_smem.at[smem_slot], out_gmem.at[epi_n_global, cta_m_slice]
                            )
                        else:
                            out_smem[smem_slot] = out_cast
                            plgpu.commit_smem()
                            plgpu.copy_smem_to_gmem(
                                out_smem.at[smem_slot], out_gmem.at[cta_m_slice, epi_n_global]
                            )
                    else:
                        plgpu.barrier_wait(res_barrier.at[smem_slot])
                        res_val = out_smem[smem_slot].astype(jnp.float32)
                        out_smem[smem_slot] = (res_val + out).astype(out_dtype)
                        plgpu.commit_smem()
                        plgpu.copy_smem_to_gmem(
                            out_smem.at[smem_slot], out_gmem.at[cta_m_slice, epi_n_global]
                        )

                plgpu.wait_load_tmem()
                plgpu.barrier_arrive(store_done_barrier.at[acc_slot])

        @pl.when(wg_idx == STORE_WG)
        def _final_wait():
            plgpu.wait_smem_to_gmem(0)

    scratch_types = {
        "xa_smem": plgpu.SMEM((max_concurrent_steps, tile_m, tile_k), xa.dtype, transforms=transforms),
        "wa_smem": plgpu.SMEM((max_concurrent_steps, tile_n, tile_k), wa.dtype, transforms=transforms),
        "wb_smem": plgpu.SMEM((max_concurrent_steps, tile_n, tile_k), wb.dtype, transforms=transforms),
        "xb_smem": (
            plgpu.SMEM((max_concurrent_steps, tile_m, tile_k), xb.dtype, transforms=transforms)
            if dual_in
            else None
        ),
        "acc_tmem": plgpu.TMEM((tile_m, tile_n * 4), jnp.float32),
        "out_smem": plgpu.SMEM(out_smem_shape, out_dtype, transforms=out_transforms),
        "ab_tma_barrier": plgpu.Barrier(
            num_arrivals=4 if dual_in else 3, num_barriers=max_concurrent_steps
        ),
        "store_done_barrier": plgpu.Barrier(
            num_arrivals=1, num_barriers=2, orders_tensor_core=True
        ),
        "mma_done_barrier": plgpu.Barrier(num_arrivals=1, num_barriers=2, orders_tensor_core=True),
        "consumed_barrier": plgpu.Barrier(
            num_arrivals=1, num_barriers=max_concurrent_steps, orders_tensor_core=True
        ),
        "res_barrier": None if residual is None else plgpu.Barrier(num_barriers=2),
    }

    out = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct(out_shape, out_dtype),
        grid=(m_iters * n_iters,),
        grid_names=("mn_linear",),
        num_threads=2,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
        scratch_types=scratch_types,
    )(
        xa,
        wa,
        wb,
        xb,
        xsa_f32,
        wsa_f32,
        wsb_f32,
        xsb_f32,
        ba_f32,
        bb_f32,
        mask_f32,
        residual,
    )
    if m_pad:
        return out[:, :m] if channel_major else out[:m]
    return out


def _dispatch_gated_2d(*args, **kwargs):
    if is_blackwell():
        return _launch_blackwell_gated_2d(*args, **kwargs)
    return _launch_gated_2d(*args, **kwargs)


def _make_bf16_op(mode: Literal["silu", "sigmoid"], channel_major: bool):
    @jax.custom_batching.custom_vmap
    def primal(xa, wa, wb, xb, ba, bb, mask, residual):
        return _dispatch_gated_2d(
            xa, wa, wb, xb, ba, bb, mask, residual, mode=mode, channel_major=channel_major
        )

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, xa, wa, wb, xb, ba, bb, mask, residual):
        b_xa, b_wa, b_wb, b_xb, b_ba, b_bb, b_mask, b_res = in_batched
        if not (b_wa or b_wb or b_ba or b_bb):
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


def _make_fp8_op(mode: Literal["silu", "sigmoid"], channel_major: bool):
    @jax.custom_batching.custom_vmap
    def primal(xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual):
        return _dispatch_gated_2d(
            xa_q,
            wa_q,
            wb_q,
            xb_q,
            ba,
            bb,
            mask,
            residual,
            xsa=xsa,
            wsa=wsa,
            wsb=wsb,
            xsb=xsb,
            mode=mode,
            channel_major=channel_major,
        )

    @primal.def_vmap
    def primal_vmap(
        axis_size, in_batched, xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual
    ):
        b_xa, b_xsa, b_wa, b_wsa, b_wb, b_wsb, b_xb, b_xsb, b_ba, b_bb, b_m, b_r = in_batched
        if not (b_wa or b_wsa or b_wb or b_wsb or b_ba or b_bb):
            bcast = lambda a, b: (
                None if a is None else (a if b else jnp.broadcast_to(a, (axis_size, *a.shape)))
            )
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


_BF16_OPS = {(m, cm): _make_bf16_op(m, cm) for m in ("silu", "sigmoid") for cm in (False, True)}
_FP8_OPS = {(m, cm): _make_fp8_op(m, cm) for m in ("silu", "sigmoid") for cm in (False, True)}


def can_use_gated(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array | None = None,
    residual: Array | None = None,
    *,
    channel_major: bool = False,
) -> bool:
    """Return True if the Mosaic GPU `gated_projection` handles these shapes (Hopper/Blackwell)."""
    if not is_mosaic_gpu() or (channel_major and residual is not None):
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
        and k % 64 == 0
        and n >= 64
        and n % 64 == 0
        and wa.shape == (n, k)
        and wb.shape == (n, k)
    )


def can_use_gated_fp8(
    xa_q: Array,
    wa_q: Array,
    wb_q: Array,
    *,
    xb_q: Array | None = None,
    residual: Array | None = None,
    channel_major: bool = False,
) -> bool:
    """Return True if the Mosaic GPU `gated_projection_fp8` handles these shapes (Hopper/Blackwell)."""
    if not is_mosaic_gpu() or (channel_major and residual is not None):
        return False
    if (
        xa_q.dtype != jnp.float8_e4m3fn
        or wa_q.dtype != jnp.float8_e4m3fn
        or wb_q.dtype != jnp.float8_e4m3fn
    ):
        return False
    if xa_q.ndim < 2 or wa_q.ndim != 2 or wb_q.ndim != 2 or wa_q.shape != wb_q.shape:
        return False
    if xb_q is not None and (xb_q.shape != xa_q.shape or xb_q.dtype != jnp.float8_e4m3fn):
        return False
    n, k = wa_q.shape
    if residual is not None and (
        residual.shape != (*xa_q.shape[:-1], n) or residual.dtype != jnp.bfloat16
    ):
        return False
    m = xa_q.size // k
    return m >= _MIN_ROWS and k >= _MIN_K and k % 64 == 0 and n % 64 == 0 and xa_q.shape[-1] == k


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
    """Compute fused gated dual projection with Hopper Mosaic GPU and pure-JAX fallback."""
    lead, k = xa.shape[:-1], xa.shape[-1]
    n = wa.shape[-2]
    m = xa.size // k
    xa_2d = xa.reshape(m, k)
    xb_2d = None if xb is None else xb.reshape(m, xb.shape[-1])
    mask_1d = None if mask is None else mask.reshape(m)
    res_2d = None if residual is None else residual.reshape(m, n)
    if use_mosaic_gpu and can_use_gated(xa_2d, wa, wb, xb_2d, res_2d, channel_major=channel_major):
        out = _BF16_OPS[(mode, channel_major)](xa_2d, wa, wb, xb_2d, ba, bb, mask_1d, res_2d)
    else:
        out = _ref_gated_2d(
            xa_2d, wa, wb, xb_2d, ba, bb, mask_1d, res_2d, mode=mode, channel_major=channel_major
        )
    return out.reshape(n, *lead) if channel_major else out.reshape(*lead, n)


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
    """Compute fused gated dual projection from `float8_e4m3fn` inputs + row/col scales."""
    lead, k = xa_q.shape[:-1], xa_q.shape[-1]
    n = wa_q.shape[0]
    m = xa_q.size // k
    xa_2d = xa_q.reshape(m, k)
    xsa_1d = xsa.reshape(m)
    xb_2d = None if xb_q is None else xb_q.reshape(m, xb_q.shape[-1])
    xsb_1d = None if xsb is None else xsb.reshape(m)
    mask_1d = None if mask is None else mask.reshape(m).astype(jnp.float32)
    res_2d = None if residual is None else residual.reshape(m, n)

    if use_mosaic_gpu and can_use_gated_fp8(
        xa_q, wa_q, wb_q, xb_q=xb_q, residual=residual, channel_major=channel_major
    ):
        out = _FP8_OPS[(mode, channel_major)](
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
