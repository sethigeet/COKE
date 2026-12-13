"""Attention kernels. Import FlashInfer only for CUDA execution."""

import torch


def attention(query, kv, *, causal, return_lse=False, scale=None):
    if query.is_cuda:
        import flashinfer

        return flashinfer.single_prefill_with_kv_cache(
            query,
            kv[0],
            kv[1],
            causal=causal,
            backend="fa2",
            return_lse=return_lse,
            sm_scale=scale,
        )
    # Explicit lower-right causal alignment for cached, rectangular attention.
    q, k, v = (t.transpose(0, 1).float() for t in (query, *kv))
    repeats = q.size(0) // k.size(0)
    scores = q @ k.repeat_interleave(repeats, 0).transpose(-2, -1)
    scores *= query.size(-1) ** -0.5 if scale is None else scale
    if causal:
        mask = torch.ones_like(scores, dtype=torch.bool).triu(k.size(1) - q.size(1) + 1)
        scores.masked_fill_(mask, -torch.inf)
    out = (
        (scores.softmax(-1) @ v.repeat_interleave(repeats, 0))
        .transpose(0, 1)
        .to(query.dtype)
    )
    return (out, scores.logsumexp(-1).T) if return_lse else out


def merge(output, lse, part, part_lse):
    if output.is_cuda:
        import flashinfer

        flashinfer.merge_state_in_place(output, lse, part, part_lse)
    else:
        total = torch.logaddexp(lse, part_lse)
        output.lerp_(part, (part_lse - total).exp().unsqueeze(-1).to(output.dtype))
        lse.copy_(total)
