"""The Pairformer of AF3 Algorithm 17, on an unbatched single `[T, Cs]` and pair
`[T, T, Cz]`. Padded tokens never affect real ones."""

import abc
import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox.nn import Identity
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from jfold.nn import (
    Attention,
    Dropout,
    FP8Weight,
    LayerNorm,
    Linear,
    PairBias,
    Transition,
    fuse_linears,
    scan_layers,
    split_key,
)


def _pair_mask(mask: Bool[Array, " T"]) -> Bool[Array, "T T"]:
    return mask[:, None] & mask[None, :]


class TriangleMultiplication(eqx.Module):
    """Triangle multiplicative update using outgoing (AF3 Algorithm 12) or incoming
    (Algorithm 13) edges."""

    norm_in: LayerNorm
    linear_p: Linear  # Cz -> 2C, the a and b projections concatenated
    linear_g: Linear  # Cz -> 2C, the gates for a and b
    norm_out: LayerNorm
    linear_out: Linear
    linear_out_g: Linear
    outgoing: bool = eqx.field(static=True)
    mosaic_gpu: bool = eqx.field(static=True, default=False)
    fp8_p: FP8Weight | None = None
    fp8_g: FP8Weight | None = None
    fp8_out: FP8Weight | None = None
    fp8_out_g: FP8Weight | None = None

    def _precompute_inference(self, mosaic_gpu: bool, *, fp8: bool = False) -> "TriangleMultiplication":
        use_fp8 = fp8 and mosaic_gpu and self.linear_p.compute_dtype == "bfloat16"
        return dataclasses.replace(
            self,
            fp8_p=FP8Weight.from_linear(self.linear_p) if use_fp8 else None,
            fp8_g=FP8Weight.from_linear(self.linear_g) if use_fp8 else None,
            fp8_out=FP8Weight.from_linear(self.linear_out) if use_fp8 else None,
            fp8_out_g=FP8Weight.from_linear(self.linear_out_g) if use_fp8 else None,
        )

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        pair_mask: Bool[Array, "T T"],
        *,
        residual: Float[Array, "T T Cz"] | None = None,
    ) -> Float[Array, "T T Cz"]:
        if (
            self.fp8_p is not None
            and self.fp8_g is not None
            and self.fp8_out is not None
            and self.fp8_out_g is not None
            and self.mosaic_gpu
            and self.linear_p.compute_dtype == "bfloat16"
            and z.shape[0] * z.shape[1] >= 4096
        ):
            from jfold.mosaic_gpu import can_use_mgpu_fp8, gated_projection_fp8, layer_norm_fp8

            zq, zsc = layer_norm_fp8(
                z.astype(jnp.bfloat16),
                self.norm_in.weight,
                self.norm_in.bias,
                eps=self.norm_in.eps,
                use_triton=self.norm_in.mosaic_gpu,
            )
            if can_use_mgpu_fp8(zq, self.fp8_p.weight, self.fp8_g.weight, channel_major=True):
                ab_cm = gated_projection_fp8(
                    zq,
                    zsc,
                    self.fp8_p.weight,
                    self.fp8_p.scale,
                    self.fp8_g.weight,
                    self.fp8_g.scale,
                    ba=self.fp8_p.bias,
                    bb=self.fp8_g.bias,
                    mask=pair_mask,
                    mode="sigmoid",
                    channel_major=True,
                )
                a_cm, b_cm = ab_cm.reshape(2, -1, *z.shape[:2])
                x = jnp.moveaxis(
                    jnp.einsum("cik,cjk->cij" if self.outgoing else "cki,ckj->cij", a_cm, b_cm),
                    0,
                    -1,
                )
                xq, xsc = layer_norm_fp8(
                    x.astype(jnp.bfloat16),
                    self.norm_out.weight,
                    self.norm_out.bias,
                    eps=self.norm_out.eps,
                    use_triton=self.norm_out.mosaic_gpu,
                )
                fused_res = (
                    residual if (residual is not None and residual.dtype == jnp.bfloat16) else None
                )
                out = gated_projection_fp8(
                    xq,
                    xsc,
                    self.fp8_out.weight,
                    self.fp8_out.scale,
                    self.fp8_out_g.weight,
                    self.fp8_out_g.scale,
                    xb_q=zq,
                    xsb=zsc,
                    ba=self.fp8_out.bias,
                    bb=self.fp8_out_g.bias,
                    residual=fused_res,
                    mode="sigmoid",
                )
                return out if (residual is None or fused_res is not None) else residual + out
        z = self.norm_in(z)
        if self.mosaic_gpu and self.linear_p.compute_dtype == "bfloat16":
            from jfold.mosaic_gpu import can_use_mgpu, gated_projection

            z_bf16 = z.astype(jnp.bfloat16)
            if can_use_mgpu(z_bf16, self.linear_p.weight, self.linear_g.weight):
                ab_cm = gated_projection(
                    z_bf16,
                    self.linear_p.weight,
                    self.linear_g.weight,
                    ba=self.linear_p.bias,
                    bb=self.linear_g.bias,
                    mask=pair_mask,
                    mode="sigmoid",
                    channel_major=True,
                )
                a_cm, b_cm = ab_cm.reshape(2, -1, *z.shape[:2])
                x = jnp.moveaxis(
                    jnp.einsum("cik,cjk->cij" if self.outgoing else "cki,ckj->cij", a_cm, b_cm),
                    0,
                    -1,
                )
            else:
                ab = gated_projection(
                    z_bf16,
                    self.linear_p.weight,
                    self.linear_g.weight,
                    ba=self.linear_p.bias,
                    bb=self.linear_g.bias,
                    mask=pair_mask,
                    mode="sigmoid",
                )
                a, b = jnp.split(ab, 2, axis=-1)
                x = jnp.einsum("ikc,jkc->ijc" if self.outgoing else "kic,kjc->ijc", a, b)
            x_norm = self.norm_out(x).astype(jnp.bfloat16)
            fused_res = residual if (residual is not None and residual.dtype == jnp.bfloat16) else None
            out = gated_projection(
                x_norm,
                self.linear_out.weight,
                self.linear_out_g.weight,
                xb=z_bf16,
                ba=self.linear_out.bias,
                bb=self.linear_out_g.bias,
                residual=fused_res,
                mode="sigmoid",
            )
            return out if (residual is None or fused_res is not None) else residual + out
        ab = self.linear_p(z) * jax.nn.sigmoid(self.linear_g(z)) * pair_mask[..., None]
        a, b = jnp.split(ab, 2, axis=-1)
        x = jnp.einsum("ikc,jkc->ijc" if self.outgoing else "kic,kjc->ijc", a, b)
        out = self.linear_out(self.norm_out(x)) * jax.nn.sigmoid(self.linear_out_g(z))
        return out if residual is None else residual + out


class TriangleAttention(eqx.Module):
    """Triangle attention around the starting node (AF3 Algorithm 14), or the ending node
    on the transposed pair, run in blocks of `chunk_size` rows if set to save memory, or
    with cuDNN's flash attention in bfloat16 if `flash`."""

    norm: LayerNorm
    linear_bias: Linear  # Cz -> heads
    attention: Attention
    chunk_size: int | None = eqx.field(default=None, static=True)
    flash: bool = eqx.field(default=False, static=True)
    mosaic_gpu: bool = eqx.field(default=False, static=True)
    fused_qkvg: Linear | None = None
    bias_log2e: Linear | None = None
    fp8_qkvg: FP8Weight | None = None

    def __call__(
        self,
        z: Float[Array, "T T Cz"],
        pair_mask: Bool[Array, "T T"],
        *,
        transpose: bool = False,
        qkvg: Linear | None = None,
    ) -> Float[Array, "T T Cz"]:
        if (
            self.flash
            and self.mosaic_gpu
            and self.attention.linear_q.compute_dtype == "bfloat16"
            and self.attention.linear_g is not None
        ):
            from jfold.mosaic_gpu import (
                can_use_mgpu_tri_attn,
                can_use_mgpu_tri_attn_qkvg,
                fp8_matmul,
                layer_norm_fp8,
                triangle_attention,
                triangle_attention_qkvg,
            )

            if self.fp8_qkvg is not None and qkvg is None and z.shape[0] >= 64:
                zq, zsc = layer_norm_fp8(
                    z.astype(jnp.bfloat16),
                    self.norm.weight,
                    self.norm.bias,
                    eps=self.norm.eps,
                    use_triton=self.norm.mosaic_gpu,
                )
                qkvg_h = fp8_matmul(
                    zq, zsc, self.fp8_qkvg.weight, self.fp8_qkvg.scale, self.fp8_qkvg.bias
                ).reshape(*z.shape[:2], 4, self.attention.num_heads, -1)
                use_log2e = self.bias_log2e is not None
                bias_lin = self.bias_log2e if use_log2e else self.linear_bias
                # Dequantize zn_q on the fly for the tiny [Cz -> H] bias GEMM (exact bf16 bias).
                bias_raw = bias_lin(zq.astype(jnp.bfloat16) * zsc[..., None].astype(jnp.bfloat16))
                bias = (
                    jnp.transpose(bias_raw, (2, 1, 0))
                    if transpose
                    else jnp.moveaxis(bias_raw, -1, 0)
                ).astype(jnp.bfloat16)
                min_bias = (
                    jnp.bfloat16(-1e9 * math.log2(math.e))
                    if use_log2e
                    else jnp.finfo(jnp.bfloat16).min / 2
                )
                bias = jnp.where(pair_mask.any(1 if transpose else 0), bias, min_bias)
                if can_use_mgpu_tri_attn_qkvg(qkvg_h, bias, col_mode=transpose):
                    o = triangle_attention_qkvg(
                        qkvg_h, bias, col_mode=transpose, bias_is_log2e=use_log2e
                    )
                    return self.attention.linear_o(o.reshape(*o.shape[:-2], -1))

            zn = self.norm(z)
            qkvg_lin = self.fused_qkvg if qkvg is None else qkvg
            if qkvg_lin is not None:
                qkvg_h = (
                    qkvg_lin(zn)
                    .astype(jnp.bfloat16)
                    .reshape(*zn.shape[:2], 4, self.attention.num_heads, -1)
                )
                use_log2e = self.bias_log2e is not None
                bias_lin = self.bias_log2e if use_log2e else self.linear_bias
                bias_raw = bias_lin(zn)
                bias = (
                    jnp.transpose(bias_raw, (2, 1, 0))
                    if transpose
                    else jnp.moveaxis(bias_raw, -1, 0)
                ).astype(jnp.bfloat16)
                min_bias = (
                    jnp.bfloat16(-1e9 * math.log2(math.e))
                    if use_log2e
                    else jnp.finfo(jnp.bfloat16).min / 2
                )
                bias = jnp.where(pair_mask.any(1 if transpose else 0), bias, min_bias)
                if can_use_mgpu_tri_attn_qkvg(qkvg_h, bias, col_mode=transpose):
                    o = triangle_attention_qkvg(
                        qkvg_h, bias, col_mode=transpose, bias_is_log2e=use_log2e
                    )
                    return self.attention.linear_o(o.reshape(*o.shape[:-2], -1))
            bias_raw = self.linear_bias(zn)
            bias = (
                jnp.transpose(bias_raw, (2, 1, 0))
                if transpose
                else jnp.moveaxis(bias_raw, -1, 0)
            ).astype(jnp.bfloat16)
            min_bias = jnp.finfo(jnp.bfloat16).min / 2
            bias = jnp.where(pair_mask.any(1 if transpose else 0), bias, min_bias)
            if transpose:
                heads = self.attention._heads
                q_h, k_h, v_h, g_h = (
                    heads(f(zn)).astype(jnp.bfloat16)
                    for f in (
                        self.attention.linear_q,
                        self.attention.linear_k,
                        self.attention.linear_v,
                        self.attention.linear_g,
                    )
                )
                if can_use_mgpu_tri_attn(q_h, k_h, v_h, g_h, bias, col_mode=True):
                    o = triangle_attention(q_h, k_h, v_h, g_h, bias, col_mode=True)
                    return self.attention.linear_o(o.reshape(*o.shape[:-2], -1))
                return jnp.swapaxes(self(jnp.swapaxes(z, 0, 1), pair_mask.T), 0, 1)
            return _flash_rows(self.attention, zn, bias, pair_mask, mosaic_gpu=True)
        if transpose:
            return jnp.swapaxes(self(jnp.swapaxes(z, 0, 1), pair_mask.T), 0, 1)
        z = self.norm(z)
        bias = jnp.moveaxis(self.linear_bias(z), -1, 0)  # [heads, T, T], shared by all rows
        if self.flash:
            return _flash_rows(self.attention, z, bias, pair_mask, mosaic_gpu=self.mosaic_gpu)
        if self.chunk_size is None:
            return jax.vmap(lambda row, m: self.attention(row, row, bias, m))(z, pair_mask)
        num_rows = z.shape[0]
        size = min(self.chunk_size, num_rows)
        padding = -num_rows % size  # padded rows are fully masked and dropped afterwards
        blocks = lambda x: jnp.pad(x, [(0, padding)] + [(0, 0)] * (x.ndim - 1)).reshape(
            -1, size, *x.shape[1:]
        )
        out = jax.lax.map(
            lambda block: _attend_rows(self.attention, bias, *block),
            (blocks(z), blocks(pair_mask)),
        )
        return out.reshape(-1, *out.shape[2:])[:num_rows]


@jax.checkpoint
def _attend_rows(
    attention: Attention,
    bias: Float[Array, "heads T T"],
    rows: Float[Array, "n T Cz"],
    mask: Bool[Array, "n T"],
) -> Float[Array, "n T Cz"]:
    return jax.vmap(lambda row, m: attention(row, row, bias, m))(rows, mask)


FLASH_ALIGN = 16  # cuDNN's backward pass needs sequence lengths that are multiples of 16


def _flash_rows(
    attention: Attention,
    rows: Float[Array, "R T Cz"],
    bias: Float[Array, "heads T T"],
    mask: Bool[Array, "R T"],
    *,
    mosaic_gpu: bool = False,
) -> Float[Array, "R T Cz"]:
    """Attend every row at once with cuDNN's flash attention (or Hopper Mosaic GPU fused
    triangle attention when `mosaic_gpu` is True) in bfloat16, so the `[R, heads, T, T]`
    logits are never stored.

    The pair mask is the outer product of the token mask, so a key is real for every real
    row or for none. The key mask therefore goes into the one bias shared by all rows; a
    separate per-row mask would be broadcast against it into the full logits shape. Rows of
    padded tokens then attend to the real keys, which keeps them finite. The token axis is
    padded to a multiple of `FLASH_ALIGN`, with those keys masked the same way."""
    num = rows.shape[1]
    heads = attention._heads
    min_bias = jnp.finfo(jnp.bfloat16).min / 2
    if mosaic_gpu and attention.linear_q.compute_dtype == "bfloat16":
        from jfold.mosaic_gpu import can_use_mgpu_tri_attn, triangle_attention

        q_h, k_h, v_h, g_h = (
            heads(f(rows)).astype(jnp.bfloat16)
            for f in (
                attention.linear_q,
                attention.linear_k,
                attention.linear_v,
                attention.linear_g,
            )
        )
        bias_m = jnp.where(mask.any(0), bias.astype(jnp.bfloat16), min_bias)
        if can_use_mgpu_tri_attn(q_h, k_h, v_h, g_h, bias_m, col_mode=False):
            o = triangle_attention(q_h, k_h, v_h, g_h, bias_m, col_mode=False)
            return attention.linear_o(o.reshape(*o.shape[:-2], -1))
    padding = -num % FLASH_ALIGN
    if padding:
        bf16 = lambda x: jnp.pad(x.astype(jnp.bfloat16), [(0, 0), (0, padding), (0, 0), (0, 0)])
        q_h, k_h, v_h = (
            bf16(heads(f(rows)))
            for f in (attention.linear_q, attention.linear_k, attention.linear_v)
        )
        keys = jnp.pad(mask.any(0), (0, padding))
        bias_p = jnp.pad(bias.astype(jnp.bfloat16), [(0, 0), (0, padding), (0, padding)])
        bias_p = jnp.where(keys, bias_p, min_bias)[None]
        o = _cudnn_attention(q_h, k_h, v_h, bias_p)[:, :num]
    else:
        q_h, k_h, v_h = (
            heads(f(rows)).astype(jnp.bfloat16)
            for f in (attention.linear_q, attention.linear_k, attention.linear_v)
        )
        bias_p = jnp.where(mask.any(0), bias.astype(jnp.bfloat16), min_bias)[None]
        o = _cudnn_attention(q_h, k_h, v_h, bias_p)
    o = o * heads(jax.nn.sigmoid(attention.linear_g(rows))).astype(o.dtype)
    return attention.linear_o(o.reshape(*o.shape[:-2], -1))


# JAX's batching rule for cuDNN attention merges every batch axis into the attention batch,
# and so needs a bias per row instead of the one bias shared by all rows. These wrappers
# batch by folding the mapped axis into the heads instead, which keeps one bias per batch
# element, and take gradients through cuDNN's own backward pass.


def _cudnn(q, k, v, bias):
    return jax.nn.dot_product_attention(q, k, v, bias=bias, implementation="cudnn")


@jax.custom_vjp
def _cudnn_attention(
    q: Float[Array, "R T H D"],
    k: Float[Array, "R T H D"],
    v: Float[Array, "R T H D"],
    bias: Float[Array, "1 H T T"],
) -> Float[Array, "R T H D"]:
    return _cudnn_forward(q, k, v, bias)


@jax.custom_batching.custom_vmap
def _cudnn_forward(q, k, v, bias):
    return _cudnn(q, k, v, bias)


@jax.custom_batching.custom_vmap
def _cudnn_backward(q, k, v, bias, g):
    return jax.vjp(_cudnn, q, k, v, bias)[1](g)


def _fold(x: Float[Array, "V R T H D"]) -> Float[Array, "R T VH D"]:
    x = jnp.moveaxis(x, 0, -3)
    return x.reshape(*x.shape[:-3], -1, x.shape[-1])


def _unfold(x: Float[Array, "R T VH D"], size: int) -> Float[Array, "V R T H D"]:
    return jnp.moveaxis(x.reshape(*x.shape[:-2], size, -1, x.shape[-1]), -3, 0)


def _fold_bias(bias: Float[Array, "V 1 H T T"]) -> Float[Array, "1 VH T T"]:
    return jnp.moveaxis(bias, 0, 1).reshape(1, -1, *bias.shape[-2:])


def _unfold_bias(bias: Float[Array, "1 VH T T"], size: int) -> Float[Array, "V 1 H T T"]:
    return jnp.moveaxis(bias.reshape(1, size, -1, *bias.shape[-2:]), 1, 0)


def _batched(size, in_batched, args):
    return [x if b else jnp.broadcast_to(x, (size, *x.shape)) for x, b in zip(args, in_batched)]


@_cudnn_forward.def_vmap
def _cudnn_forward_vmap(size, in_batched, q, k, v, bias):
    q, k, v, bias = _batched(size, in_batched, (q, k, v, bias))
    return _unfold(_cudnn_forward(_fold(q), _fold(k), _fold(v), _fold_bias(bias)), size), True


@_cudnn_backward.def_vmap
def _cudnn_backward_vmap(size, in_batched, q, k, v, bias, g):
    q, k, v, bias, g = _batched(size, in_batched, (q, k, v, bias, g))
    dq, dk, dv, dbias = _cudnn_backward(_fold(q), _fold(k), _fold(v), _fold_bias(bias), _fold(g))
    return (_unfold(dq, size), _unfold(dk, size), _unfold(dv, size), _unfold_bias(dbias, size)), (
        True,
    ) * 4


_cudnn_attention.defvjp(
    lambda q, k, v, bias: (_cudnn_forward(q, k, v, bias), (q, k, v, bias)),
    lambda res, g: _cudnn_backward(*res, g),
)


def with_flash_triangle_attention[M](model: M, flash: bool = True) -> M:
    """Return `model` with every `TriangleAttention` using cuDNN's flash attention in
    bfloat16 (see `TriangleAttention`), or not if `flash` is False."""
    is_attention = lambda x: isinstance(x, TriangleAttention)
    return jax.tree.map(
        lambda x: dataclasses.replace(x, flash=flash) if is_attention(x) else x,
        model,
        is_leaf=is_attention,
    )


def with_triangle_chunks[M](model: M, chunk_size: int | None) -> M:
    """Return `model` with every `TriangleAttention` running `chunk_size` rows at a time,
    or all at once if None."""
    is_attention = lambda x: isinstance(x, TriangleAttention)
    return jax.tree.map(
        lambda x: dataclasses.replace(x, chunk_size=chunk_size) if is_attention(x) else x,
        model,
        is_leaf=is_attention,
    )


class AttentionPairBias(eqx.Module):
    """Self-attention on the single with pair bias (unconditioned AF3 Algorithm 24)."""

    norm_s: LayerNorm
    pair_bias: PairBias
    attention: Attention

    def __call__(
        self,
        s: Float[Array, "T Cs"],
        z: Float[Array, "T T Cz"],
        mask: Bool[Array, " T"],
        bias: Float[Array, "heads T T"] | None = None,
    ) -> Float[Array, "T Cs"]:
        a = self.norm_s(s)
        pair_bias = self.pair_bias(z)
        if bias is not None:
            pair_bias = pair_bias + bias
        return self.attention(a, a, pair_bias, mask)


class SingleUpdate(eqx.Module):
    """Update the single with attention biased by the pair, followed by a transition."""

    attention: AttentionPairBias
    transition: Transition
    post_norm: LayerNorm | Identity = eqx.field(default_factory=Identity)

    def __call__(
        self,
        s: Float[Array, "T Cs"],
        z: Float[Array, "T T Cz"],
        mask: Bool[Array, " T"],
        bias: Float[Array, "heads T T"] | None = None,
    ) -> Float[Array, "T Cs"]:
        s = s + self.attention(s, z, mask, bias)
        s = s + self.transition(s)
        return self.post_norm(s)


def _no_dropout(dropout: Dropout | Identity) -> bool:
    return isinstance(dropout, Identity) or bool(dropout.inference) or dropout.rate == 0


class PairformerLayer(eqx.Module):
    """One Pairformer block (AF3 Algorithm 17), which returns the single unchanged if
    `single` is None."""

    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    tri_att_start: TriangleAttention
    tri_att_end: TriangleAttention
    transition_z: Transition
    single: SingleUpdate | None
    dropout_row: Dropout | Identity = eqx.field(default_factory=Identity)
    dropout_column: Dropout | Identity = eqx.field(default_factory=Identity)

    def __call__(
        self,
        s: Float[Array, "T Cs"] | None,
        z: Float[Array, "T T Cz"],
        mask: Bool[Array, " T"],
        bias: Float[Array, "heads T T"] | None = None,
        *,
        key: PRNGKeyArray | None = None,
        qkvg_start: Linear | None = None,
        qkvg_end: Linear | None = None,
    ) -> tuple[Float[Array, "T Cs"] | None, Float[Array, "T T Cz"]]:
        k1, k2, k3, k4 = split_key(key, 4)
        pair_mask = _pair_mask(mask)
        if _no_dropout(self.dropout_row):
            z = self.tri_mul_out(z, pair_mask, residual=z)
            z = self.tri_mul_in(z, pair_mask, residual=z)
            z = z + self.tri_att_start(z, pair_mask, qkvg=qkvg_start)
        else:
            z = z + self.dropout_row(self.tri_mul_out(z, pair_mask), key=k1)
            z = z + self.dropout_row(self.tri_mul_in(z, pair_mask), key=k2)
            z = z + self.dropout_row(self.tri_att_start(z, pair_mask, qkvg=qkvg_start), key=k3)
        if _no_dropout(self.dropout_column):
            z = z + self.tri_att_end(z, pair_mask, transpose=True, qkvg=qkvg_end)
        else:
            z = z + self.dropout_column(
                self.tri_att_end(z, pair_mask, transpose=True, qkvg=qkvg_end), key=k4
            )
        z = z + self.transition_z(z)
        return (s if self.single is None else self.single(s, z, mask, bias)), z


class PairMixerLayer(eqx.Module):
    """A PairMixer block, which is a Pairformer block without triangle attention."""

    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    transition_z: Transition
    single: SingleUpdate | None
    dropout_row: Dropout | Identity = eqx.field(default_factory=Identity)

    def __call__(
        self,
        s: Float[Array, "T Cs"] | None,
        z: Float[Array, "T T Cz"],
        mask: Bool[Array, " T"],
        bias: Float[Array, "heads T T"] | None = None,
        *,
        key: PRNGKeyArray | None = None,
    ) -> tuple[Float[Array, "T Cs"] | None, Float[Array, "T T Cz"]]:
        k1, k2 = split_key(key)
        pair_mask = _pair_mask(mask)
        if _no_dropout(self.dropout_row):
            z = self.tri_mul_out(z, pair_mask, residual=z)
            z = self.tri_mul_in(z, pair_mask, residual=z)
        else:
            z = z + self.dropout_row(self.tri_mul_out(z, pair_mask), key=k1)
            z = z + self.dropout_row(self.tri_mul_in(z, pair_mask), key=k2)
        z = z + self.transition_z(z)
        return (s if self.single is None else self.single(s, z, mask, bias)), z


class AbstractPairformer(eqx.Module):
    """A trunk's pair stack, which updates the single and the pair."""

    @abc.abstractmethod
    def __call__(
        self,
        s: Float[Array, "T Cs"] | None,
        z: Float[Array, "T T Cz"],
        mask: Bool[Array, " T"],
        *,
        key: PRNGKeyArray | None = None,
    ) -> tuple[Float[Array, "T Cs"] | None, Float[Array, "T T Cz"]]: ...


class PairformerStack(AbstractPairformer):
    """Identical `PairformerLayer`s or `PairMixerLayer`s, stacked and scanned."""

    layers: PairformerLayer | PairMixerLayer

    def __call__(
        self,
        s: Float[Array, "T Cs"] | None,
        z: Float[Array, "T T Cz"],
        mask: Bool[Array, " T"],
        bias: Float[Array, "heads T T"] | None = None,
        *,
        key: PRNGKeyArray | None = None,
    ) -> tuple[Float[Array, "T Cs"] | None, Float[Array, "T T Cz"]]:
        num_layers = self.layers.tri_mul_out.linear_p.weight.shape[0]
        if isinstance(self.layers, PairformerLayer):
            ta_s, ta_e = self.layers.tri_att_start, self.layers.tri_att_end
            att_s, att_e = ta_s.attention, ta_e.attention
            if (
                ta_s.flash
                and ta_s.mosaic_gpu
                and ta_e.flash
                and ta_e.mosaic_gpu
                and att_s.linear_g is not None
                and att_e.linear_g is not None
                and att_s.linear_q.compute_dtype == "bfloat16"
                and att_e.linear_q.compute_dtype == "bfloat16"
                and z.shape[0] >= 64
            ):
                from jfold.mosaic_gpu import is_supported

                hd_s = att_s.linear_q.weight.shape[-2] // att_s.num_heads
                hd_e = att_e.linear_q.weight.shape[-2] // att_e.num_heads
                if is_supported() and hd_s in (32, 64, 128) and hd_e in (32, 64, 128):
                    unroll = min(num_layers, 8)
                    if ta_s.fused_qkvg is not None and ta_e.fused_qkvg is not None:

                        def step_prefused(layer, carry, k):
                            return layer(*carry, mask, bias, key=k)

                        return scan_layers(
                            step_prefused, (s, z), self.layers, key=key, unroll=unroll
                        )

                    qkvg_s = fuse_linears(
                        att_s.linear_q, att_s.linear_k, att_s.linear_v, att_s.linear_g
                    )
                    qkvg_e = fuse_linears(
                        att_e.linear_q, att_e.linear_k, att_e.linear_v, att_e.linear_g
                    )

                    def step_fused(item, carry, k):
                        layer, qs, qe = item
                        return layer(*carry, mask, bias, key=k, qkvg_start=qs, qkvg_end=qe)

                    return scan_layers(
                        step_fused, (s, z), (self.layers, qkvg_s, qkvg_e), key=key, unroll=unroll
                    )

        def step(layer, carry, k):
            return layer(*carry, mask, bias, key=k)

        unroll = min(num_layers, 8) if self.layers.tri_mul_out.mosaic_gpu else 1
        return scan_layers(step, (s, z), self.layers, key=key, unroll=unroll)
