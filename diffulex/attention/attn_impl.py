import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange

from diffulex_kernel import (
    store_kv_cache_distinct_layout,
    store_kv_cache_unified_layout,
    chunked_prefill_attn_unified,
)
from diffulex.attention.metadata import AttnMetaDataBase


ATTN_IMPLS = {"naive", "triton"}


def reference_torch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    scale: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full-window torch attention reference path for debugging numerical drift."""
    q_ref = q.transpose(0, 1).contiguous()  # [nh, s, hd]
    k_ref = k.transpose(0, 1).contiguous()  # [nkvh, s, hd]
    v_ref = v.transpose(0, 1).contiguous()  # [nkvh, s, hd]
    if num_kv_heads != num_heads:
        repeat_factor = num_heads // num_kv_heads
        k_ref = k_ref.repeat_interleave(repeat_factor, dim=0)
        v_ref = v_ref.repeat_interleave(repeat_factor, dim=0)
    scores = torch.matmul(
        q_ref.to(torch.float32),
        k_ref.transpose(-1, -2).to(torch.float32),
    ) * scale
    if mask is not None:
        scores = scores + mask.to(scores.dtype)
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_ref.dtype)
    o = torch.matmul(probs, v_ref.to(probs.dtype))
    return o.transpose(0, 1).contiguous()


def _store_unified_kv_cache_reference(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    slots = slot_mapping.to(device=k.device, dtype=torch.long)
    valid = slots >= 0
    if not bool(valid.any().item()):
        return

    page_size = k_cache.shape[1]
    valid_slots = slots[valid]
    page_ids = valid_slots // page_size
    page_offsets = valid_slots % page_size
    k_cache[page_ids, page_offsets] = k[valid].to(k_cache.dtype)
    v_cache[page_ids, page_offsets] = v[valid].to(v_cache.dtype)


def reference_d2f_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    attn_metadata: AttnMetaDataBase,
    *,
    num_heads: int,
    num_kv_heads: int,
    scale: float,
) -> torch.Tensor:
    if attn_metadata.kv_cache_layout != "unified":
        raise NotImplementedError("naive D2F reference attention currently supports only unified KV cache layout.")

    if k_cache.numel() and v_cache.numel() and attn_metadata.need_kv_cache_store:
        _store_unified_kv_cache_reference(k, v, k_cache, v_cache, attn_metadata.slot_mapping)

    output = torch.zeros_like(q)
    cu = attn_metadata.cu_seqlens_q
    if cu is None or attn_metadata.valid_slices is None:
        return reference_torch_attention(
            q,
            k,
            v,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            scale=scale,
        )

    num_reqs = int(cu.numel()) - 1
    num_groups = num_heads // num_kv_heads
    if num_groups != 1:
        k_repeat = lambda x: x.repeat_interleave(num_groups, dim=1)
        v_repeat = lambda x: x.repeat_interleave(num_groups, dim=1)
    else:
        k_repeat = lambda x: x
        v_repeat = lambda x: x

    block_size = int(attn_metadata.block_size)
    page_size = int(attn_metadata.page_size)
    is_prefix_full = bool(getattr(attn_metadata, "is_prefix_full", False))
    is_block_causal = bool(getattr(attn_metadata, "is_block_causal", False))
    is_prefill_flags = list(getattr(attn_metadata, "is_prefill", []) or [])

    for req_id in range(num_reqs):
        q_start = int(cu[req_id].item())
        q_end = int(cu[req_id + 1].item())
        q_len = q_end - q_start
        valid_slice = int(attn_metadata.valid_slices[req_id].item())
        valid_q_len = max(0, min(q_len, valid_slice - q_start))
        if valid_q_len <= 0:
            continue

        context_len = int(attn_metadata.context_lens[req_id].item())
        q_req = q[q_start : q_start + valid_q_len]
        k_new = k[q_start : q_start + valid_q_len]
        v_new = v[q_start : q_start + valid_q_len]

        if context_len > 0:
            cache_positions = torch.arange(context_len, device=q.device, dtype=torch.long)
            page_rel_ids = cache_positions // page_size
            page_offsets = cache_positions % page_size
            page_abs_ids = attn_metadata.page_tables[req_id, page_rel_ids].to(torch.long)
            cache_valid = page_abs_ids >= 0

            k_cached = torch.zeros(
                context_len,
                num_kv_heads,
                q.shape[-1],
                dtype=k.dtype,
                device=q.device,
            )
            v_cached = torch.zeros_like(k_cached)
            if bool(cache_valid.any().item()):
                k_cached[cache_valid] = k_cache[page_abs_ids[cache_valid], page_offsets[cache_valid]].to(k.dtype)
                v_cached[cache_valid] = v_cache[page_abs_ids[cache_valid], page_offsets[cache_valid]].to(v.dtype)
        else:
            cache_valid = torch.empty(0, dtype=torch.bool, device=q.device)
            k_cached = torch.empty(0, num_kv_heads, q.shape[-1], dtype=k.dtype, device=q.device)
            v_cached = torch.empty_like(k_cached)

        k_all = k_repeat(torch.cat([k_cached, k_new], dim=0))
        v_all = v_repeat(torch.cat([v_cached, v_new], dim=0))

        q_heads = q_req.transpose(0, 1).contiguous().to(torch.float32)
        k_heads = k_all.transpose(0, 1).contiguous().to(torch.float32)
        scores = torch.matmul(q_heads, k_heads.transpose(-1, -2)) * scale

        cache_mask = cache_valid.expand(valid_q_len, context_len)
        new_mask = torch.ones(valid_q_len, valid_q_len, dtype=torch.bool, device=q.device)
        if is_block_causal:
            rel_q = torch.arange(valid_q_len, device=q.device, dtype=torch.long)
            rel_kv = torch.arange(valid_q_len, device=q.device, dtype=torch.long)
            abs_q = context_len + rel_q
            abs_kv = context_len + rel_kv
            block_mask = ((abs_q // block_size + 1) * block_size)[:, None] > abs_kv[None, :]
            if is_prefix_full and req_id < len(is_prefill_flags) and is_prefill_flags[req_id]:
                prefix_len = int(attn_metadata.prefix_lens[req_id].item())
                padded_prefix_len = int(attn_metadata.padded_prefix_lens[req_id].item())
                pure_prefix_mask = (rel_q < prefix_len)[:, None] & (rel_kv < prefix_len)[None, :]
                padded_prefix_mask = (
                    ((rel_q >= prefix_len) & (rel_q < padded_prefix_len))[:, None]
                    & (rel_kv < padded_prefix_len)[None, :]
                )
                block_extend_mask = block_mask & (rel_q >= padded_prefix_len)[:, None]
                new_mask = pure_prefix_mask | padded_prefix_mask | block_extend_mask
            else:
                new_mask = block_mask

        attn_mask = torch.cat([cache_mask, new_mask], dim=1)
        scores = scores.masked_fill(~attn_mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v_all.transpose(0, 1).contiguous().to(probs.dtype))
        output[q_start : q_start + valid_q_len] = out.transpose(0, 1).contiguous()

    return output


@torch.compiler.disable
def triton_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> torch.Tensor:
    # Keep Triton JIT/autotune state out of torch.compile; CUDA graph capture
    # still records the launched kernels.
    from diffulex.attention import fetch_attn_metadata

    attn_metadata: AttnMetaDataBase = fetch_attn_metadata()
    is_unified_layout = attn_metadata.kv_cache_layout == "unified"
    if k_cache.numel() and v_cache.numel():
        if attn_metadata.need_kv_cache_store:
            store_kv_cache = store_kv_cache_unified_layout if is_unified_layout else store_kv_cache_distinct_layout
            store_kv_cache(k, v, k_cache, v_cache, attn_metadata.slot_mapping, attn_metadata)
    return chunked_prefill_attn_unified(q, k, v, k_cache, v_cache, attn_metadata)


class Attention(nn.Module):
    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        attn_impl: str = "triton",
    ):
        super().__init__()
        if attn_impl not in ATTN_IMPLS:
            raise ValueError(f"attn_impl must be one of {sorted(ATTN_IMPLS)}, got: {attn_impl}")
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.attn_impl = attn_impl
        self.k_cache = self.v_cache = torch.tensor([])

        self.q_shape = {
            "nh": self.num_heads,
            "hd": self.head_dim,
        }
        self.kv_shape = {
            "nkvh": self.num_kv_heads,
            "hd": self.head_dim,
        }
        # Import the specified fetch function
        from diffulex.attention import fetch_attn_metadata

        self.fetch_attn_metadata = fetch_attn_metadata

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if q.dim() == 2:
            q = rearrange(q, "s (nh hd) -> s nh hd", **self.q_shape)
        elif q.dim() == 3:
            q = q
        else:
            raise ValueError(f"Unsupported q ndim for Attention: {q.dim()}")

        if k.dim() == 2:
            k = rearrange(k, "s (nkvh hd) -> s nkvh hd", **self.kv_shape)
        elif k.dim() == 3:
            k = k
        else:
            raise ValueError(f"Unsupported k ndim for Attention: {k.dim()}")

        # Some callers pass V as a strided view from packed QKV. The Triton
        # chunked prefill kernel requires contiguous V rows for this layout.
        if v.dim() == 2:
            v = rearrange(v, "s (nkvh hd) -> s nkvh hd", **self.kv_shape).contiguous()
        elif v.dim() == 3:
            v = v.contiguous()
        else:
            raise ValueError(f"Unsupported v ndim for Attention: {v.dim()}")
        
        if q.shape[0] == 0:
            return rearrange(q, "s nh hd -> s (nh hd)").contiguous()

        if self.attn_impl == "naive":
            attn_metadata: AttnMetaDataBase = self.fetch_attn_metadata()
            o = reference_d2f_attention(
                q,
                k,
                v,
                self.k_cache,
                self.v_cache,
                attn_metadata,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                scale=self.scale,
            )
            return rearrange(o, "s nh hd -> s (nh hd)").contiguous()

        if self.attn_impl != "triton":
            raise ValueError(f"Unsupported attn_impl: {self.attn_impl}")

        k_cache, v_cache = self.k_cache, self.v_cache

        o = triton_attention(q, k, v, k_cache, v_cache)

        # Final reshape
        return rearrange(o, "s nh hd -> s (nh hd)").contiguous()
