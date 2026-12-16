"""Exact query-blocked SDPA for inference without quadratic peak storage.

Chunking query rows preserves all keys and causal or masked attention semantics.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

_ORIGINAL_SDPA = F.scaled_dot_product_attention
QUERY_BLOCK = 128


def bounded_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, *, scale=None, enable_gqa=False):
    if query.size(-2) <= QUERY_BLOCK or dropout_p != 0.0 or torch.is_grad_enabled():
        return _ORIGINAL_SDPA(query, key, value, attn_mask, dropout_p,
                              is_causal, scale=scale, enable_gqa=enable_gqa)
    output = query.new_empty((*query.shape[:-1], value.size(-1)))
    for start in range(0, query.size(-2), QUERY_BLOCK):
        stop = min(start + QUERY_BLOCK, query.size(-2))
        mask = attn_mask
        if mask is not None and mask.size(-2) != 1:
            mask = mask[..., start:stop, :]
        if is_causal:
            causal = (torch.arange(key.size(-2), device=query.device)[None, :] <=
                      torch.arange(start, stop, device=query.device)[:, None])
            if mask is None:
                mask = causal
            elif mask.dtype == torch.bool:
                mask = mask & causal
            else:
                mask = mask.masked_fill(~causal, float('-inf'))
        output[..., start:stop, :] = _ORIGINAL_SDPA(
            query[..., start:stop, :], key, value, mask, dropout_p, False,
            scale=scale, enable_gqa=enable_gqa)
    return output


def install_bounded_sdpa():
    F.scaled_dot_product_attention = bounded_sdpa
