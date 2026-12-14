#  Copyright (c) Prior Labs GmbH 2026.
"""Attention weights of test rows over train rows, for the attention readout.

The model's attention kernels never materialize the `(M, N)` weight matrix. These
helpers rebuild it from the same queries and keys, for inspection only.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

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
    with torch.autocast(device_type=q_BMHD.device.type, enabled=False):
        q_BMHD = q_BMHD.float()
        k_BNJD = k_BNJD.float()
        heads_per_key = H // J
        weights_BMN = q_BMHD.new_zeros((B, M, N))
        # One head at a time keeps the peak memory at a few `(B, M, N)` tensors.
        for h in range(H):
            scores_BMN = torch.einsum(
                "bmd,bnd->bmn", q_BMHD[:, :, h], k_BNJD[:, :, h // heads_per_key]
            )
            weights_BMN += torch.softmax(scores_BMN / math.sqrt(D), dim=-1)
    return weights_BMN / H


@contextlib.contextmanager
def capture_icl_attention_weights(block: nn.Module) -> Iterator[list[torch.Tensor]]:
    """Record the test-row attention weights of an ICL transformer block.

    While active, every call of `block` appends the `(B, M, N)` weights its
    attention puts on the train rows to the yielded list. `block` must have an
    `icl_attention` with an `attention_weights` method and the pre-attention
    `layernorm`, and take `(x_BRE, single_eval_pos, ...)` with an optional
    `cached_kv` keyword, as the ICL blocks of TabPFN v3 and v3.5 do. The hook sees
    the block's whole input, before the block chunks it to save memory.
    """
    captured: list[torch.Tensor] = []

    def hook(module: nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
        x_BRE = args[0]
        single_eval_pos = args[1] if len(args) > 1 else kwargs["single_eval_pos"]
        captured.append(
            module.icl_attention.attention_weights(
                module.layernorm(x_BRE),
                single_eval_pos,
                cached_kv=kwargs.get("cached_kv"),
            )
        )

    handle = block.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield captured
    finally:
        handle.remove()
