"""Single-layer KV offload and restore for contiguous, preallocated buffers."""

import torch

from .backends import attention as _attention
from .backends import merge
from .transfer import Transfer


def resident(query: torch.Tensor, device_kv: torch.Tensor) -> torch.Tensor:
    """Attend to the entire resident KV, with queries aligned to its last tokens."""
    return _attention(query, device_kv, causal=True)


class PrefixCache(Transfer):
    """Bind a pinned CPU prefix to a CUDA KV buffer containing prefix and suffix.

    Both buffers use [2, tokens, kv_heads, head_dim]. The host length determines
    the prefix boundary. The caller populates the device suffix before attention.
    Use one instance per in-flight request on a single compute stream. Operations
    enqueue work asynchronously and order completion on the caller's stream.
    """

    def __init__(
        self,
        host_kv: torch.Tensor,
        device_kv: torch.Tensor,
        group_tokens: int | None = None,
    ):
        if host_kv.device.type != "cpu" or not host_kv.is_pinned():
            raise ValueError("host_kv must be pinned CPU memory")
        if not device_kv.is_cuda:
            raise ValueError("device_kv must be a CUDA tensor")
        if any(kv.ndim != 4 or kv.size(0) != 2 for kv in (host_kv, device_kv)):
            raise ValueError(
                "KV buffers must have shape [2, tokens, kv_heads, head_dim]"
            )
        if host_kv.dtype != device_kv.dtype or host_kv.shape[2:] != device_kv.shape[2:]:
            raise ValueError(
                "KV buffers must have matching dtype, KV heads and head dimension"
            )
        if not host_kv.is_contiguous() or not device_kv.is_contiguous():
            raise ValueError("KV buffers must be contiguous")
        self.prefix_tokens = host_kv.size(1)
        self.suffix_tokens = device_kv.size(1) - self.prefix_tokens
        if self.prefix_tokens == 0 or self.suffix_tokens < 0:
            raise ValueError("The host prefix must be nonempty and fit in device_kv")
        if group_tokens is None:
            group_tokens = self.prefix_tokens
        if group_tokens <= 0:
            raise ValueError("group_tokens must be positive")

        super().__init__(host_kv, device_kv, group_tokens)

    def _check_query(self, query):
        if (
            query.ndim != 3
            or query.size(0) != self.suffix_tokens
            or self.suffix_tokens == 0
        ):
            raise ValueError(
                "Expected one query per suffix token in [tokens, heads, dim]"
            )
        if query.device != self.device_kv.device or query.dtype != self.device_kv.dtype:
            raise ValueError("Query and device KV must share device and dtype")
        if query.size(2) != self.device_kv.size(3) or query.size(
            1
        ) % self.device_kv.size(2):
            raise ValueError(
                "Expected matching head dimensions and a multiple of KV heads"
            )

    def bulk_restore(self, query: torch.Tensor) -> torch.Tensor:
        """Copy the whole prefix in one K and one V transfer, then attend once."""
        self._check_query(query)
        whole = (slice(0, self.prefix_tokens),)
        compute = self._transfer(self.device_kv, self.host_kv, whole)
        compute.wait_event(self._done)
        return resident(query, self.device_kv)

    def grouped_restore(self, query: torch.Tensor) -> torch.Tensor:
        """Wait for all transfer groups, then attend once over the complete KV."""
        self._check_query(query)
        self.restore()
        return resident(query, self.device_kv)

    def _suffix_attention(self, query):
        suffix = self.device_kv[:, self.prefix_tokens :]
        return _attention(query, suffix, causal=True, return_lse=True)

    def _merge_group(self, query, group, output, lse):
        # All prefix positions precede all queries. Only the suffix needs masking.
        part, part_lse = _attention(
            query, self.device_kv[:, group], causal=False, return_lse=True
        )
        merge(output, lse, part, part_lse)

    def split_serial(self, query: torch.Tensor) -> torch.Tensor:
        """Restore all groups before running split attention and merging its outputs."""
        self._check_query(query)
        self.restore()
        output, lse = self._suffix_attention(query)
        for group in self.groups:
            self._merge_group(query, group, output, lse)
        return output

    def split_overlap(self, query: torch.Tensor) -> torch.Tensor:
        """Attend to the resident suffix while copying, then consume each ready group."""
        self._check_query(query)
        compute = self._transfer(self.device_kv, self.host_kv, self.groups, self._ready)
        output, lse = self._suffix_attention(query)
        for group, ready in zip(self.groups, self._ready):
            compute.wait_event(ready)
            self._merge_group(query, group, output, lse)
        return output
