"""CUDA event diagnostics, collected in a separate eager forward."""

from contextlib import contextmanager

import torch


class Trace:
    def __init__(self):
        self.origin = torch.cuda.Event(enable_timing=True)
        self.origin.record()
        self.intervals = {"copy": [], "attention": []}

    @contextmanager
    def interval(self, kind):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        yield
        end.record()
        self.intervals[kind].append((start, end))

    def report(self):
        torch.cuda.synchronize()

        def spans(kind):
            return [
                (self.origin.elapsed_time(a), self.origin.elapsed_time(b))
                for a, b in self.intervals[kind]
            ]

        copies, attention = spans("copy"), spans("attention")
        # Each interval list is ordered and disjoint on its own stream.
        i = j = 0
        overlap = 0.0
        while i < len(copies) and j < len(attention):
            a, b = copies[i]
            c, d = attention[j]
            overlap += max(0, min(b, d) - max(a, c))
            if b <= d:
                i += 1
            else:
                j += 1
        return {
            "copy_window_ms": sum(b - a for a, b in copies),
            "overlap_window_ms": overlap,
        }
