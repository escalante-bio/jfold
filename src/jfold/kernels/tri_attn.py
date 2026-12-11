"""Hopper (SM90) Pallas Mosaic GPU fused-QKVG TriangleAttention (cuDNN fallback on SM100+)."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Float

from jfold.kernels.common import LOG2E, is_hopper, num_sms, pl, plgpu

_SEQ_ALIGN = 128


def _ref_tri_attn_qkvg(
    qkvg: Float[Array, "A B 4 H D"],
    bias: Float[Array, "H T T"],
    *,
    col_mode: bool = False,
    bias_is_log2e: bool = False,
) -> Float[Array, "A B H D"]:
    if bias_is_log2e:
        bias = (bias.astype(jnp.float32) * (1.0 / LOG2E)).astype(bias.dtype)
    q, k, v, g = qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3]
    if col_mode:
        q, k, v, g = (jnp.swapaxes(x, 0, 1) for x in (q, k, v, g))
    seq_len = q.shape[1]
    if q.shape[-1] % 8 == 0 and q.shape[-1] <= 128:
        from jfold.blocks.pairformer import FLASH_ALIGN, _cudnn_attention

        pad = -seq_len % FLASH_ALIGN
        if pad:
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            q_p = jnp.pad(q.astype(jnp.bfloat16), [(0, 0), (0, pad), (0, 0), (0, 0)])
            k_p = jnp.pad(k.astype(jnp.bfloat16), [(0, 0), (0, pad), (0, 0), (0, 0)])
            v_p = jnp.pad(v.astype(jnp.bfloat16), [(0, 0), (0, pad), (0, 0), (0, 0)])
            b_p = jnp.pad(bias.astype(jnp.bfloat16), [(0, 0), (0, pad), (0, 0)])
            b_p = jnp.pad(b_p, [(0, 0), (0, 0), (0, pad)], constant_values=min_bias)
            o = _cudnn_attention(q_p, k_p, v_p, b_p[None])[:, :seq_len]
        else:
            o = _cudnn_attention(
                q.astype(jnp.bfloat16),
                k.astype(jnp.bfloat16),
                v.astype(jnp.bfloat16),
                bias.astype(jnp.bfloat16)[None],
            )
    else:
        o = jax.nn.dot_product_attention(q, k, v, bias=bias[None])
    o = o * jax.nn.sigmoid(g).astype(o.dtype)
    return jnp.swapaxes(o, 0, 1) if col_mode else o


def _launch_pinned(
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
    scale_log2e = (head_dim**-0.5) * LOG2E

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


def _launch_streaming(
    qkvg: jax.Array,
    bias_l2: jax.Array,
    *,
    col_mode: bool,
) -> jax.Array:
    """Streaming-bias Hopper Mosaic GPU TriangleAttention for arbitrary `T` and `D in {32,64,128}`."""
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
    scale_log2e = (head_dim**-0.5) * LOG2E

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


def _launch_tri_attn_qkvg(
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
        else (jnp.maximum(bias.astype(jnp.float32), -1e9) * LOG2E).astype(jnp.bfloat16)
    )
    seq_pad = -seq_len % _SEQ_ALIGN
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
        target_ctas = max(256, 2 * num_sms())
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

        out = _launch_pinned(qkvg, bias_l2, col_mode=col_mode, rows_per_cta=rpc)
        if row_pad:
            out = out[:, :rows] if col_mode else out[:rows]
    else:
        out = _launch_streaming(qkvg, bias_l2, col_mode=col_mode)

    if seq_pad:
        out = out[:seq_len] if col_mode else out[:, :seq_len]
    return out


def _make_tri_attn_qkvg_op(col_mode: bool, bias_is_log2e: bool):
    @jax.custom_batching.custom_vmap
    def primal(qkvg, bias):
        return _launch_tri_attn_qkvg(qkvg, bias, col_mode=col_mode, bias_is_log2e=bias_is_log2e)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, qkvg, bias):
        b_q, b_b = in_batched
        q_b = qkvg if b_q else jnp.broadcast_to(qkvg, (axis_size, *qkvg.shape))
        b_arr = bias if b_b else jnp.broadcast_to(bias, (axis_size, *bias.shape))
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


_TRI_ATTN_QKVG_OPS = {
    (cm, l2): _make_tri_attn_qkvg_op(cm, l2) for cm in (False, True) for l2 in (False, True)
}


def can_use_tri_attn_qkvg(qkvg: Array, bias: Array, *, col_mode: bool = False) -> bool:
    """Return True if fused-QKVG Hopper Mosaic GPU TriangleAttention handles these shapes.

    On Blackwell (SM100), cuDNN 9.x FlashAttention-4 is faster than a custom Mosaic GPU kernel
    for TriangleAttention, so Blackwell routes directly to `_ref_tri_attn_qkvg` (cuDNN).
    """
    if not is_hopper() or qkvg.ndim != 5 or qkvg.shape[2] != 4:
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
    if use_mosaic_gpu and can_use_tri_attn_qkvg(qkvg, bias, col_mode=col_mode):
        return _TRI_ATTN_QKVG_OPS[(col_mode, bias_is_log2e)](qkvg, bias)
    return _ref_tri_attn_qkvg(qkvg, bias, col_mode=col_mode, bias_is_log2e=bias_is_log2e)
