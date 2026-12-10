"""Sequence-local atom attention of AF3 Algorithm 7, where blocks of `queries` atoms
attend to `keys` atoms around them."""

import abc

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from jfold.nn import Attention, fuse_linears, split_fused, to_float32


class Windows(eqx.Module):
    queries: eqx.AbstractVar[int]
    keys: eqx.AbstractVar[int]

    @abc.abstractmethod
    def key_index(
        self, mask: Bool[Array, " N"]
    ) -> tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]]:
        """Return each block's key atom indices and a mask of the real ones."""

    def num_blocks(self, num_atoms: int) -> int:
        return -(-num_atoms // self.queries)

    def query_blocks(self, x: Float[Array, "N ..."]) -> Float[Array, "NW queries ..."]:
        """Split per-atom values into query blocks, zero-padded past the last atom."""
        num_blocks = self.num_blocks(x.shape[0])
        x = jnp.pad(x, [(0, num_blocks * self.queries - x.shape[0])] + [(0, 0)] * (x.ndim - 1))
        return x.reshape(num_blocks, self.queries, *x.shape[1:])

    def _centered(self, num_atoms: int) -> Int[Array, "NW keys"]:
        start = jnp.arange(self.num_blocks(num_atoms)) * self.queries
        return start[:, None] - (self.keys - self.queries) // 2 + jnp.arange(self.keys)


class CenteredWindows(Windows):
    """AF3's windows, centered on each query block, with out-of-range keys masked."""

    queries: int = eqx.field(static=True, default=32)
    keys: int = eqx.field(static=True, default=128)

    def key_index(self, mask):
        index = self._centered(mask.shape[0])
        in_range = (index >= 0) & (index < mask.shape[0])
        index = jnp.clip(index, 0, mask.shape[0] - 1)
        return index, in_range & mask[index]


class ShiftedWindows(Windows):
    """OpenFold3's windows, centered but shifted to stay within the real atoms."""

    queries: int = eqx.field(static=True, default=32)
    keys: int = eqx.field(static=True, default=128)

    def key_index(self, mask):
        index = self._centered(mask.shape[0])
        num_real = mask.sum()
        underflow = jax.nn.relu(-index[:, 0])
        overflow = jax.nn.relu(index[:, -1] - (num_real - 1))
        index = index + jnp.where(underflow > 0, underflow, -overflow)[:, None]
        in_range = (index >= 0) & (index < num_real)
        index = jnp.clip(index, 0, mask.shape[0] - 1)
        return index, in_range & mask[index]


class LocalAttention(eqx.Module):
    """`Attention` within windows, biased by the windowed atom pair."""

    attention: Attention
    windows: Windows

    def __call__(
        self,
        q_x: Float[Array, "N d"],
        kv_x: Float[Array, "N d"],
        bias: Float[Array, "heads NW queries keys"],
        key_mask: Bool[Array, " N"],
        *,
        window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]] | None = None,
    ) -> Float[Array, "N d"]:
        att = self.attention
        # Project once per atom before windowing so overlapping key windows do not repeat K/V.
        if q_x is kv_x:
            q, k, v, g = split_fused(
                fuse_linears(att.linear_q, att.linear_k, att.linear_v, att.linear_g)(q_x),
                att.linear_q,
                att.linear_k,
                att.linear_v,
                att.linear_g,
            )
        else:
            q, g = split_fused(
                fuse_linears(att.linear_q, att.linear_g)(q_x), att.linear_q, att.linear_g
            )
            k, v = split_fused(
                fuse_linears(att.linear_k, att.linear_v)(kv_x), att.linear_k, att.linear_v
            )
        return self._attend(q, k, v, g, bias, key_mask, window_index=window_index)

    def _attend(
        self,
        q: Float[Array, "N d"],
        k: Float[Array, "N d"],
        v: Float[Array, "N d"],
        g: Float[Array, "N d"],
        bias: Float[Array, "heads NW queries keys"],
        key_mask: Bool[Array, " N"],
        *,
        window_index: tuple[Int[Array, "NW keys"], Bool[Array, "NW keys"]] | None = None,
        mosaic_gpu: bool = False,
        pre_masked: bool = False,
        bias_is_log2e: bool = False,
    ) -> Float[Array, "N d"]:
        att = self.attention
        if (
            mosaic_gpu
            and att.flash
            and isinstance(self.windows, CenteredWindows)
            and self.windows.queries == 32
            and self.windows.keys == 128
            and att.linear_q.compute_dtype == "bfloat16"
        ):
            from jfold.mosaic_gpu import can_use_mgpu_local_window_attn, local_window_attention

            q_h, k_h, v_h, g_h = (att._heads(x).astype(jnp.bfloat16) for x in (q, k, v, g))
            bias_b = bias.astype(jnp.bfloat16)
            if not pre_masked:
                _, valid = self.windows.key_index(key_mask) if window_index is None else window_index
                bias_b = jnp.where(valid[None, :, None, :], bias_b, jnp.bfloat16(-1e9))
            if can_use_mgpu_local_window_attn(
                q_h, k_h, v_h, g_h, bias_b, queries=self.windows.queries, keys=self.windows.keys
            ):
                out = local_window_attention(
                    q_h,
                    k_h,
                    v_h,
                    g_h,
                    bias_b,
                    queries=self.windows.queries,
                    keys=self.windows.keys,
                    bias_is_log2e=bias_is_log2e,
                )
                return att.linear_o(out.reshape(*out.shape[:-2], -1))
        index, valid = self.windows.key_index(key_mask) if window_index is None else window_index
        q_w = self.windows.query_blocks(att._heads(q))
        k_w = att._heads(k)[index]
        v_w = att._heads(v)[index]
        if att.flash:
            q_w = q_w.astype(jnp.bfloat16)
            k_w = k_w.astype(jnp.bfloat16)
            v_w = v_w.astype(jnp.bfloat16)
            bias_w = bias.astype(jnp.bfloat16)
        else:
            q_w, k_w, v_w, bias_w = to_float32((q_w, k_w, v_w, bias))
        out = jax.vmap(
            lambda q, k, v, b, m: jax.nn.dot_product_attention(
                q, k, v, bias=b, mask=m[None, None, :]
            ),
            in_axes=(0, 0, 0, 1, 0),
        )(q_w, k_w, v_w, bias_w, valid)
        out = out.reshape(-1, *out.shape[2:])[: q.shape[0]]
        out = out * att._heads(jax.nn.sigmoid(g)).astype(out.dtype)
        return att.linear_o(out.reshape(*out.shape[:-2], -1))
