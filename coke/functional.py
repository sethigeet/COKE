"""Attention over a fixed prefix and an append-only, resident suffix."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .backends import attention, merge
from .storage import Workspace

_STRATEGIES = {}


def register_strategy(name):
    def register(fn):
        if name in _STRATEGIES or name == "native":
            raise ValueError(f"Duplicate strategy: {name}")
        _STRATEGIES[name] = fn
        return fn

    return register


@dataclass(frozen=True)
class Config:
    strategy: str = "split_overlap"
    group_tokens: int = 4096
    storage: str = "full"
    staging_buffers: int = 2
    prefetch: bool = False
    retain: bool = False
    prefetch_policy: str = "none"

    @property
    def policy(self):
        # Preserve prefetch=True for callers of the original adapter.
        return "layer" if self.prefetch else self.prefetch_policy

    def __post_init__(self):
        if self.prefetch_policy not in ("none", "layer", "group_pipeline"):
            raise ValueError("Unknown prefetch policy")
        if self.prefetch_policy == "group_pipeline" and (
            self.prefetch or self.storage != "streaming"
        ):
            raise ValueError(
                "group_pipeline requires streaming and replaces prefetch=True"
            )
        if self.strategy != "native" and self.strategy not in _STRATEGIES:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        if self.group_tokens < 1 or self.staging_buffers < 1:
            raise ValueError("Group and buffer sizes must be positive")
        if self.storage not in ("streaming", "full"):
            raise ValueError("Unknown storage policy")
        if self.storage == "streaming" and (
            self.strategy != "split_overlap" or self.retain
        ):
            raise ValueError("Streaming requires split_overlap without retention")


@register_strategy("resident")
def resident(q, kv, workspace, layer, scale):
    prefix = workspace.retained.get(layer, workspace.layers[layer])
    return attention(q, torch.cat((prefix, kv), dim=1), causal=True, scale=scale)


@register_strategy("bulk_restore")
@register_strategy("grouped_restore")
def restore(q, kv, workspace, layer, scale):
    workspace.start(layer)
    for i in range(len(workspace.groups)):
        workspace.take(layer, i)
    full = torch.cat((workspace.slots[0], kv), dim=1)
    workspace.finish(layer)
    with workspace.interval("attention"):
        return attention(q, full, causal=True, scale=scale)


@register_strategy("split_serial")
@register_strategy("split_overlap")
def split(q, kv, workspace, layer, scale):
    workspace.start(layer)
    serial = workspace.config.strategy == "split_serial"
    if serial:
        ready = [workspace.take(layer, i) for i in range(len(workspace.groups))]
    with workspace.interval("attention"):
        out, lse = attention(q, kv, causal=True, return_lse=True, scale=scale)
    for i in range(len(workspace.groups)):
        group = ready[i] if serial else workspace.take(layer, i)
        with workspace.interval("attention"):
            part, part_lse = attention(
                q, group, causal=False, return_lse=True, scale=scale
            )
        # The partial state owns its output. Its KV slot is already free
        # on the compute stream, even while the merge is running.
        workspace.release(layer, i)
        with workspace.interval("attention"):
            merge(out, lse, part, part_lse)
    workspace.finish(layer)
    return out


class Request:
    """One independent continuation. Inputs are post-position-encoding Q/K/V."""

    def __init__(self, prefix, config=Config()):
        from dataclasses import replace

        if config.strategy == "native":
            raise ValueError("Use cache=None for native SDPA")
        if config.strategy == "bulk_restore":
            config = replace(config, group_tokens=prefix.length)
        prefix.prepare(config.strategy)
        self.workspace = Workspace(prefix, config)
        self.suffix = {}
        self.next_layer = 0

    def attend(self, q, k, v, layer, scale):
        w = self.workspace
        if layer != self.next_layer or not 0 <= layer < len(w.layers):
            raise ValueError("Run each request in layer order starting at zero")
        ref = w.layers[layer]
        if (
            q.ndim != 4
            or q.size(0) != 1
            or not q.size(2)
            or k.shape != v.shape
            or k.shape != (1, ref.size(2), q.size(2), ref.size(3))
            or q.size(3) != ref.size(3)
            or q.size(1) % k.size(1)
            or any(t.device != w.device or t.dtype != ref.dtype for t in (q, k, v))
        ):
            raise ValueError("Expected batch-one [B,H,T,D] Q/K/V matching the prefix")
        query = q[0].transpose(0, 1).contiguous()
        kv = torch.stack((k[0].transpose(0, 1), v[0].transpose(0, 1)))
        if layer in self.suffix:
            kv = torch.cat((self.suffix[layer], kv), dim=1)
        self.suffix[layer] = kv
        strategy = resident if layer in w.retained else _STRATEGIES[w.config.strategy]
        out = strategy(query, kv, w, layer, scale)
        self.next_layer = (layer + 1) % len(w.layers)
        return out.transpose(0, 1).unsqueeze(0)


def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    cache=None,
    layer_idx=None,
):
    if cache is None:
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    if attn_mask is not None or dropout_p or not is_causal or layer_idx is None:
        raise ValueError(
            "Cached inference requires causal, unmasked attention and layer_idx"
        )
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        raise ValueError("COKE is inference-only")
    return cache.attend(query, key, value, layer_idx, scale)
