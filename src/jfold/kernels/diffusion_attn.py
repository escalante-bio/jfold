"""Hopper (SM90) and Blackwell (SM100) Mosaic GPU diffusion attention kernels."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Float

from jfold.kernels.common import LOG2E, is_blackwell, is_hopper, is_mosaic_gpu, pl, plgpu


def qkvg_seq_align(seq_len: int, head_dim: int) -> int:
    """Return the padded sequence length used by `fused_qkvg_attention`."""
    if is_blackwell():
        return max(128, -(-seq_len // 128) * 128)
    align = 256 if (seq_len >= 256 and head_dim <= 64) else 128
    return max(128, -(-seq_len // align) * align)


def _ref_qkvg_attn(
    qkvg: Float[Array, "B M 4 H D"],
    bias: Float[Array, "H M M"],
    *,
    bias_is_log2e: bool = False,
) -> Float[Array, "B M H D"]:
    b_eff = (bias.astype(jnp.float32) / LOG2E).astype(bias.dtype) if bias_is_log2e else bias
    q, k, v, g = qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3]
    seq_len, head_dim = q.shape[1], q.shape[-1]
    if seq_len % 16 == 0 and head_dim % 8 == 0 and head_dim <= 128:
        o = jax.nn.dot_product_attention(q, k, v, bias=b_eff[None], implementation="cudnn")
    else:
        o = jax.nn.dot_product_attention(q, k, v, bias=b_eff[None])
    return o * jax.nn.sigmoid(g).astype(o.dtype)


def _launch_qkvg_attn(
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
    scale_log2e = (head_dim**-0.5) * LOG2E

    bias_l2 = (
        bias
        if bias_is_log2e
        else (jnp.maximum(bias.astype(jnp.float32), -1e9) * LOG2E).astype(jnp.bfloat16)
    )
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


def _launch_blackwell_qkvg_attn(
    qkvg: Float[Array, "B M 4 H D"],
    bias: Float[Array, "H M M"],
    *,
    bias_is_log2e: bool = False,
) -> Float[Array, "B M H D"]:
    """Blackwell (SM100) `tcgen05_mma` + `TMEM` fused-QKVG diffusion token attention."""
    batch, seq_len, _, num_heads, head_dim = qkvg.shape
    dtype = qkvg.dtype
    block_q = 128
    block_kv = 64
    stages = 2
    t_pad = qkvg_seq_align(seq_len, head_dim)
    num_q_tiles = t_pad // block_q
    kv_steps = t_pad // block_kv
    scale_log2e = (head_dim**-0.5) * LOG2E

    bias_l2 = (
        bias
        if bias_is_log2e
        else (jnp.maximum(bias.astype(jnp.float32), -1e9) * LOG2E).astype(jnp.bfloat16)
    )
    seq_pad = t_pad - seq_len
    if seq_pad:
        qkvg = jnp.pad(qkvg, [(0, 0), (0, seq_pad), (0, 0), (0, 0), (0, 0)])
        bias_l2 = jnp.pad(bias_l2, [(0, 0), (0, seq_pad), (0, 0)])
        bias_l2 = jnp.pad(
            bias_l2, [(0, 0), (0, 0), (0, seq_pad)], constant_values=jnp.bfloat16(-1e9)
        )

    elem_bytes = jnp.dtype(dtype).itemsize
    d_swizzle = plgpu.find_swizzle(min(64, head_dim) * elem_bytes * 8)
    d_transforms = (
        plgpu.TilingTransform((8, d_swizzle // elem_bytes)),
        plgpu.SwizzleTransform(d_swizzle),
    )
    b_swizzle = plgpu.find_swizzle(block_kv * elem_bytes * 8)
    b_transforms = (
        plgpu.TilingTransform((8, b_swizzle // elem_bytes)),
        plgpu.SwizzleTransform(b_swizzle),
    )

    COMPUTE_WG = 0
    MEM_MMA_WG = 1
    TMA_WARP = 0
    MMA_WARP = 1

    def kernel(
        qkvg_ref,
        bias_ref,
        out_ref,
        qo_smem,
        k_smem,
        v_smem,
        p_smem,
        b_smem,
        qk_tmem,
        pv_tmem,
        q_bar,
        g_bar,
        k_bar,
        v_bar,
        b_bar,
        k_cons,
        v_cons,
        b_cons,
        p_ready,
        qk_done,
        pv_done,
        qk_cons,
        pv_cons,
    ):
        b_idx = lax.axis_index("b")
        q_tile = lax.axis_index("q_tile")
        head = lax.axis_index("head")
        wg_idx = lax.axis_index("wg")
        q_s = pl.ds(q_tile * block_q, block_q)

        @pl.when(wg_idx == COMPUTE_WG)
        def _compute_wg():
            m_i = plgpu.layout_cast(
                jnp.full((block_q,), -jnp.inf, jnp.float32), plgpu.Layout.TCGEN05.reduce((1,))
            )
            l_i = plgpu.layout_cast(
                jnp.full((block_q,), 0.0, jnp.float32), plgpu.Layout.TCGEN05.reduce((1,))
            )
            acc = plgpu.layout_cast(
                jnp.full((block_q, head_dim), 0.0, jnp.float32), plgpu.Layout.TCGEN05
            )

            def kv_loop(kv_step, carry):
                acc, m_i, l_i = carry
                slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))

                plgpu.barrier_wait(qk_done.at[0])
                qk = plgpu.async_load_tmem(qk_tmem, layout=plgpu.Layout.TCGEN05)
                plgpu.wait_load_tmem()
                plgpu.barrier_arrive(qk_cons.at[0])

                plgpu.barrier_wait(b_bar.at[slot])
                b_val = b_smem[slot].astype(jnp.float32)
                plgpu.barrier_arrive(b_cons.at[slot])

                qk = qk * scale_log2e + b_val
                m_ij = jnp.maximum(m_i, qk.max(axis=1))
                alpha = jnp.exp2(m_i - m_ij)
                p = jnp.exp2(qk - lax.broadcast_in_dim(m_ij, qk.shape, (0,)))
                m_i = m_ij
                l_i = l_i * alpha + p.sum(axis=1)

                p_smem[...] = p.astype(dtype)
                plgpu.commit_smem()
                plgpu.barrier_arrive(p_ready.at[0])

                acc = acc * lax.broadcast_in_dim(alpha, (block_q, head_dim), (0,))

                plgpu.barrier_wait(pv_done.at[0])
                pv = plgpu.async_load_tmem(pv_tmem, layout=plgpu.Layout.TCGEN05)
                plgpu.wait_load_tmem()
                plgpu.barrier_arrive(pv_cons.at[0])
                acc = acc + pv
                return acc, m_i, l_i

            acc, m_i, l_i = lax.fori_loop(0, kv_steps, kv_loop, (acc, m_i, l_i))
            plgpu.copy_gmem_to_smem(qkvg_ref.at[b_idx, q_s, 3, head], qo_smem, g_bar.at[0])
            acc = acc / lax.broadcast_in_dim(l_i, (block_q, head_dim), (0,))
            plgpu.barrier_wait(g_bar.at[0])
            acc = acc * jax.nn.sigmoid(qo_smem[...].astype(jnp.float32))
            qo_smem[...] = acc.astype(dtype)
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(qo_smem, out_ref.at[b_idx, q_s, head])
            plgpu.wait_smem_to_gmem(0)

        @pl.when(wg_idx == MEM_MMA_WG)
        def _mem_mma_wg():
            @plgpu.warp_map
            def _per_warp(warp_id):
                @pl.when(warp_id == TMA_WARP)
                def _tma():
                    plgpu.copy_gmem_to_smem(
                        qkvg_ref.at[b_idx, q_s, 0, head], qo_smem, q_bar.at[0]
                    )

                    def _kv_tma(kv_step, _):
                        slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))
                        kv_s = pl.ds(kv_step * block_kv, block_kv)

                        @pl.when(kv_step >= stages)
                        def _wait_cons():
                            plgpu.barrier_wait(k_cons.at[slot])
                            plgpu.barrier_wait(v_cons.at[slot])
                            plgpu.barrier_wait(b_cons.at[slot])

                        plgpu.copy_gmem_to_smem(
                            qkvg_ref.at[b_idx, kv_s, 1, head], k_smem.at[slot], k_bar.at[slot]
                        )
                        plgpu.copy_gmem_to_smem(
                            bias_ref.at[head, q_s, kv_s], b_smem.at[slot], b_bar.at[slot]
                        )
                        plgpu.copy_gmem_to_smem(
                            qkvg_ref.at[b_idx, kv_s, 2, head], v_smem.at[slot], v_bar.at[slot]
                        )

                    lax.fori_loop(0, kv_steps, _kv_tma, None)

                @pl.when(warp_id == MMA_WARP)
                def _mma():
                    plgpu.barrier_wait(q_bar.at[0])

                    def _kv_mma(kv_step, _):
                        slot = lax.rem(kv_step, jnp.array(stages, kv_step.dtype))

                        @pl.when(kv_step > 0)
                        def _wait_qk():
                            plgpu.barrier_wait(qk_cons.at[0])

                        plgpu.barrier_wait(k_bar.at[slot])
                        plgpu.tcgen05_mma(
                            qk_tmem, qo_smem, k_smem.at[slot].T, k_cons.at[slot], accumulate=False
                        )
                        plgpu.tcgen05_commit_arrive(qk_done.at[0])

                        @pl.when(kv_step > 0)
                        def _wait_pv():
                            plgpu.barrier_wait(pv_cons.at[0])

                        plgpu.barrier_wait(p_ready.at[0])
                        plgpu.barrier_wait(v_bar.at[slot])
                        plgpu.tcgen05_mma(
                            pv_tmem, p_smem, v_smem.at[slot], v_cons.at[slot], accumulate=False
                        )
                        plgpu.tcgen05_commit_arrive(pv_done.at[0])

                    lax.fori_loop(0, kv_steps, _kv_mma, None)

    scratch_types = {
        "qo_smem": plgpu.SMEM((block_q, head_dim), dtype, transforms=d_transforms),
        "k_smem": plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
        "v_smem": plgpu.SMEM((stages, block_kv, head_dim), dtype, transforms=d_transforms),
        "p_smem": plgpu.SMEM((block_q, block_kv), dtype, transforms=b_transforms),
        "b_smem": plgpu.SMEM((stages, block_q, block_kv), dtype, transforms=b_transforms),
        "qk_tmem": plgpu.TMEM((block_q, block_kv), jnp.float32),
        "pv_tmem": plgpu.TMEM((block_q, head_dim), jnp.float32),
        "q_bar": plgpu.Barrier(num_barriers=1),
        "g_bar": plgpu.Barrier(num_barriers=1),
        "k_bar": plgpu.Barrier(num_barriers=stages),
        "v_bar": plgpu.Barrier(num_barriers=stages),
        "b_bar": plgpu.Barrier(num_barriers=stages),
        "k_cons": plgpu.Barrier(num_barriers=stages, orders_tensor_core=True),
        "v_cons": plgpu.Barrier(num_barriers=stages, orders_tensor_core=True),
        "b_cons": plgpu.Barrier(num_barriers=stages),
        "p_ready": plgpu.Barrier(num_barriers=1),
        "qk_done": plgpu.Barrier(num_barriers=1, orders_tensor_core=True),
        "pv_done": plgpu.Barrier(num_barriers=1, orders_tensor_core=True),
        "qk_cons": plgpu.Barrier(num_barriers=1, orders_tensor_core=True),
        "pv_cons": plgpu.Barrier(num_barriers=1, orders_tensor_core=True),
    }

    out = plgpu.kernel(
        kernel,
        out_type=jax.ShapeDtypeStruct((batch, t_pad, num_heads, head_dim), dtype),
        grid=(batch, num_q_tiles, num_heads),
        grid_names=("b", "q_tile", "head"),
        num_threads=2,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
        scratch_types=scratch_types,
    )(qkvg, bias_l2)
    return out[:, :seq_len] if seq_pad else out


def _make_qkvg_attn_op(bias_is_log2e: bool):
    @jax.custom_batching.custom_vmap
    def primal(qkvg, bias):
        if is_blackwell():
            return _launch_blackwell_qkvg_attn(qkvg, bias, bias_is_log2e=bias_is_log2e)
        return _launch_qkvg_attn(qkvg, bias, bias_is_log2e=bias_is_log2e)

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


_QKVG_ATTN_OPS = {False: _make_qkvg_attn_op(False), True: _make_qkvg_attn_op(True)}


def can_use_qkvg_attn(qkvg: Array, bias: Array) -> bool:
    """Return True if Mosaic GPU `fused_qkvg_attention` supports these shapes."""
    if not is_mosaic_gpu() or qkvg.ndim not in (4, 5) or qkvg.shape[-3] != 4:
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
    """Compute `softmax(Q K^T / sqrt(D) + bias) V * sigmoid(G)` directly from fused `qkvg`."""
    unbatched = qkvg.ndim == 4
    q5 = qkvg[None] if unbatched else qkvg
    if use_mosaic_gpu and can_use_qkvg_attn(q5, bias):
        out = _QKVG_ATTN_OPS[bias_is_log2e](q5, bias)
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
    b_eff = (bias.astype(jnp.float32) / LOG2E).astype(bias.dtype) if bias_is_log2e else bias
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
    return out[:, :num_atoms] * jax.nn.sigmoid(g).astype(out.dtype)


def _launch_local_window_attn(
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
    scale_log2e = (head_dim**-0.5) * LOG2E

    bias_l2 = (
        bias
        if bias_is_log2e
        else (jnp.maximum(bias.astype(jnp.float32), -1e9) * LOG2E).astype(jnp.bfloat16)
    )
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
        return _launch_local_window_attn(q, k, v, g, bias, bias_is_log2e=bias_is_log2e)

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


_LOCAL_WIN_OPS = {False: _make_local_window_attn_op(False), True: _make_local_window_attn_op(True)}


def can_use_local_window_attn(
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    bias: Array,
    *,
    queries: int = 32,
    keys: int = 128,
) -> bool:
    """Return True if Hopper Mosaic GPU `local_window_attention` supports these shapes.

    On Blackwell (SM100), `tcgen05_mma` enforces M >= 128 (4x padding waste on 32-row windows),
    so Blackwell routes 32x128 local window attention to pure JAX/XLA which is faster.
    """
    if not is_hopper() or queries != 32 or keys != 128:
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
    """Compute gather-free centered-window atom attention with fused `sigmoid(g)` gating."""
    unbatched = q.ndim == 3
    q4, k4, v4, g4 = (x[None] for x in (q, k, v, g)) if unbatched else (q, k, v, g)
    if use_mosaic_gpu and can_use_local_window_attn(
        q4, k4, v4, g4, bias, queries=queries, keys=keys
    ):
        out = _LOCAL_WIN_OPS[bias_is_log2e](q4, k4, v4, g4, bias)
    else:
        out = _ref_local_window_attn(q4, k4, v4, g4, bias, bias_is_log2e=bias_is_log2e)
    return out[0] if unbatched else out
