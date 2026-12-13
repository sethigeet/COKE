"""Read-only prefix snapshots and per-request staging storage."""

from contextlib import nullcontext

import torch


class Prefix:
    """A homogeneous stack of layers, each [2, tokens, heads, dim]."""

    def __init__(self, layers):
        self.layers = tuple(layers)
        if not self.layers:
            raise ValueError("Expected at least one KV layer")
        first = self.layers[0]
        if first.ndim != 4 or first.size(0) != 2 or min(first.shape) < 1:
            raise ValueError("Expected nonempty [2, tokens, heads, dim] KV")
        self.device = first.device
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use a CPU reference or CUDA prefix")
        if first.is_cuda and first.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("FlashInfer requires FP16 or BF16 KV")
        self.length = first.size(1)
        if any(
            t.shape != first.shape or t.device != self.device or t.dtype != first.dtype
            for t in self.layers
        ):
            raise ValueError(
                "All layers must have matching KV geometry, dtype and device"
            )
        self.offloaded = False

    def prepare(self, mode):
        """Move once outside the timed forward. Finish copies before changing ownership."""
        offload = mode not in ("native", "resident")
        if offload == self.offloaded:
            return
        if self.device.type == "cuda":
            if offload:
                target = tuple(
                    torch.empty_like(t, device="cpu", pin_memory=True)
                    for t in self.layers
                )
                for dst, src in zip(target, self.layers):
                    dst.copy_(src, non_blocking=True)
            else:
                target = tuple(
                    t.to(self.device, non_blocking=True) for t in self.layers
                )
            torch.cuda.current_stream(self.device).synchronize()
            self.layers = target
        self.offloaded = offload

    @property
    def pinned_bytes(self):
        return sum(t.nbytes for t in self.layers if t.is_pinned())


class Workspace:
    """One compute stream owns a workspace. Release each slot after its last KV read."""

    def __init__(self, prefix, config):
        self.prefix = prefix
        self.config = config
        self.layers = prefix.layers
        self.device = prefix.device
        self.groups = tuple(
            slice(i, min(i + config.group_tokens, prefix.length))
            for i in range(0, prefix.length, config.group_tokens)
        )
        self.stream = None
        self.trace = None
        self.pending = {}
        self.retained = {}
        self.slots = []
        if config.strategy in ("native", "resident"):
            return
        if self.device.type == "cuda":
            self.stream = torch.cuda.Stream(device=self.device)
        width = prefix.length
        slots = 1
        if config.storage == "streaming":
            width = min(width, config.group_tokens)
            slots = min(config.staging_buffers, len(self.groups))
        self.slots = [
            torch.empty(
                (2, width, *self.layers[0].shape[2:]),
                device=self.device,
                dtype=self.layers[0].dtype,
            )
            for _ in range(slots)
        ]

    def interval(self, kind):
        return self.trace.interval(kind) if self.trace else nullcontext()

    def enqueue(self, layer, index):
        group = self.groups[index]
        source = self.layers[layer][:, group]
        if self.config.storage == "streaming":
            # Keep the ring continuous across layers, including odd group counts.
            position = layer * len(self.groups) + index
            dest = self.slots[position % len(self.slots)][:, : source.size(1)]
        else:
            dest = self.slots[0][:, group]
        event = None
        if self.stream is None:
            dest.copy_(source)
        else:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream), self.interval("copy"):
                for dst, src in zip(dest, source):
                    dst.copy_(src, non_blocking=True)
                event = self.stream.record_event()
        self.pending[layer, index] = dest, event

    def take(self, layer, index):
        dest, event = self.pending.pop((layer, index))
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)
        return dest

    def start(self, layer):
        count = (
            len(self.slots) if self.config.storage == "streaming" else len(self.groups)
        )
        for i in range(count):
            if (layer, i) not in self.pending:
                self.enqueue(layer, i)

    def release(self, layer, index):
        """Queue the next use of a streaming slot behind its last attention kernel."""
        if self.config.storage != "streaming":
            return
        advance, group = divmod(index + len(self.slots), len(self.groups))
        if advance and self.config.policy != "group_pipeline":
            return
        if layer + advance < len(self.layers):
            self.enqueue(layer + advance, group)

    def finish(self, layer):
        if self.config.retain:
            self.retained[layer] = self.slots[0].clone()
        if self.config.policy == "layer" and layer + 1 < len(self.layers):
            self.start(layer + 1)
