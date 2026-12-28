#  Copyright (c) Prior Labs GmbH 2026.
"""Attention weights of test rows over train rows, for the attention readout.

The model's attention kernels never materialize the `(M, N)` weight matrix. These
helpers rebuild it from the same queries and keys, for inspection only.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import nn

    from tabpfn.architectures.kv_cache import KVCacheEntry, QuantizedKVCacheEntry


def dense_cached_keys(
    cached_kv: KVCacheEntry | QuantizedKVCacheEntry,
) -> torch.Tensor:
    """The keys of a KV cache entry, dequantized if the entry is quantized."""
    key = cached_kv.key
    assert key is not None, "cached key is None"
    key_scale = getattr(cached_kv, "key_scale", None)
    if key_scale is None:
        return key
    return key.float() * key_scale.float()


def head_averaged_attention_weights(
    q_BMHD: torch.Tensor,
    k_BNJD: torch.Tensor,
    softmax_scaling_layer: nn.Module | None = None,
) -> torch.Tensor:
    """Softmax attention weights of M queries over N keys, averaged over heads.

    Matches the attention the model computes: optional softmax scaling of the
    queries, then `softmax(q k^T / sqrt(D))`. With fewer key heads `J` than query
    heads `H` (grouped-query attention), query head `h` reads key head
    `h // (H // J)`, as `repeat_interleave` does in the attention dispatch.

    Args:
        q_BMHD: Queries, `(B, M, H, D)`.
        k_BNJD: Keys, `(B, N, J, D)`, with `H` divisible by `J`.
        softmax_scaling_layer: The attention's softmax scaling module, if any. It
            is applied to the queries with `n = N`.

    Returns:
        `(B, M, N)` float32 weights. Each row is non-negative and sums to 1.
    """
    B, M, H, D = q_BMHD.shape
    N, J = k_BNJD.shape[1], k_BNJD.shape[2]
    assert H % J == 0, f"{H} query heads cannot share {J} key heads"
    if softmax_scaling_layer is not None:
        q_BMHD = softmax_scaling_layer(q_BMHD, N)
    # Scaled queries can exceed the fp16 range in the scores, so compute in fp32.
    # Casting the inputs is not enough: under an active autocast, einsum would
    # still run in fp16 and the scores could overflow to inf before the softmax.
    dtype = torch.promote_types(q_BMHD.dtype, torch.float32)
    with torch.autocast(device_type=q_BMHD.device.type, enabled=False):
        q_BMHD = q_BMHD.to(dtype)
        k_BNJD = k_BNJD.to(dtype)
        heads_per_key = H // J
        weights_BMN = q_BMHD.new_zeros((B, M, N))
        # One head at a time keeps the peak memory at a few `(B, M, N)` tensors.
        for h in range(H):
            scores_BMN = torch.einsum(
                "bmd,bnd->bmn", q_BMHD[:, :, h], k_BNJD[:, :, h // heads_per_key]
            )
            weights_BMN += torch.softmax(scores_BMN / math.sqrt(D), dim=-1)
    return weights_BMN / H


def icl_block_attention_weights(
    block: nn.Module,
    x_BRE: torch.Tensor,
    single_eval_pos: int,
    *,
    cached_kv: KVCacheEntry | QuantizedKVCacheEntry | None = None,
) -> torch.Tensor:
    """The `(B, M, N)` attention weights an ICL block puts on the train rows.

    Takes the block's own input, before it chunks it to save memory. `block` must
    have an `icl_attention` with an `attention_weights` method and the
    pre-attention `layernorm`, as the ICL blocks of TabPFN v3 and v3.5 do. The
    architecture calls this from its forward, on that forward's own input, rather
    than through a hook on the shared block, which concurrent forwards would fire.
    """
    return block.icl_attention.attention_weights(
        block.layernorm(x_BRE), single_eval_pos, cached_kv=cached_kv
    )
