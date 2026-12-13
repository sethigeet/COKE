"""Grouped transfers ordered on the caller's CUDA stream."""

import torch


class Transfer:
    def __init__(self, host_kv, device_kv, group_tokens):
        self.host_kv = host_kv
        self.device_kv = device_kv
        self.prefix_tokens = host_kv.size(1)
        self.transfer = torch.cuda.Stream(device=device_kv.device)
        self.groups = tuple(
            slice(start, min(start + group_tokens, self.prefix_tokens))
            for start in range(0, self.prefix_tokens, group_tokens)
        )
        self._ready = [torch.cuda.Event() for _ in self.groups]
        self._start = torch.cuda.Event()
        self._done = torch.cuda.Event()

    def _compute_stream(self):
        if torch.cuda.current_device() != self.device_kv.device.index:
            raise ValueError(
                "Make the device holding device_kv current before using the cache"
            )
        return torch.cuda.current_stream()

    def _transfer(self, destination, source, groups, ready=None):
        """Copy groups after prior work on the compute stream and record _done.

        If given, ready[i] is recorded as soon as groups[i] has landed. The caller
        decides when the compute stream waits. Returns the compute stream.
        """
        compute = self._compute_stream()
        self._start.record(compute)
        with torch.cuda.stream(self.transfer):
            self.transfer.wait_event(self._start)
            for index, group in enumerate(groups):
                # K and V occupy separate contiguous planes in [2, tokens, heads, dim].
                for plane in range(2):
                    destination[plane, group].copy_(
                        source[plane, group], non_blocking=True
                    )
                if ready is not None:
                    ready[index].record(self.transfer)
            self._done.record(self.transfer)
        return compute

    def offload(self) -> torch.cuda.Event:
        """Copy the device prefix to host. Synchronize the returned event before CPU reads."""
        compute = self._transfer(self.host_kv, self.device_kv, self.groups)
        compute.wait_event(self._done)
        return self._done

    def restore(self) -> None:
        """Restore the grouped prefix before subsequent work on the current stream."""
        compute = self._transfer(self.device_kv, self.host_kv, self.groups, self._ready)
        compute.wait_event(self._done)
