"""Benchmark one-layer prefix offload and restore with PyTorch and FlashInfer.

Example:
    python benchmarks/benchmark_prefix_offload.py --prefix-tokens 32768 \
        --suffix-tokens 1 128 512 --group-tokens 4096 8192 16384

All KV tensors use FP16 and NHD layout. The prefix starts in pinned host
memory for restore measurements. The suffix's Q, K, and V start on device.
This benchmark models one attention layer with a contiguous prefix.
"""

import argparse
import json
import math
import statistics
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import flashinfer
import torch


# Allow the standalone script to run from an uninstalled checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coke import PrefixCache, resident

DTYPE = torch.float16
TOLERANCE = {"atol": 0.001, "rtol": 0.005}


class TracedCache(PrefixCache):
    """Instrument one eager diagnostic iteration outside the timed runs."""

    def __init__(self, host_kv, device_kv, group_tokens):
        super().__init__(host_kv, device_kv, group_tokens)
        self._ready = [torch.cuda.Event(enable_timing=True) for _ in self.groups]
        self.events = {
            name: torch.cuda.Event(enable_timing=True)
            for name in ("suffix_start", "suffix_end", "prefix_attention_start", "done")
        }

    def _suffix_attention(self, query):
        self.events["suffix_start"].record()
        state = super()._suffix_attention(query)
        self.events["suffix_end"].record()
        return state

    def _merge_group(self, query, group, output, lse):
        if group == self.groups[0]:
            self.events["prefix_attention_start"].record()
        super()._merge_group(query, group, output, lse)

    def trace(self, query):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self.split_overlap(query)
        self.events["done"].record()
        self.events["done"].synchronize()
        self.events["first_group_ready"] = self._ready[0]
        self.events["last_group_ready"] = self._ready[-1]
        return {name: start.elapsed_time(event) for name, event in self.events.items()}


class PrefixBenchmark:
    def __init__(self, args, suffix_tokens):
        self.args = args
        self.prefix_tokens = args.prefix_tokens
        kv_shape = (2, args.prefix_tokens + suffix_tokens, args.kv_heads, args.head_dim)
        self.reference = torch.randn(kv_shape, dtype=DTYPE, device="cuda")
        self.device_kv = self.reference.clone()
        self.host_kv = torch.empty(
            (2, args.prefix_tokens, args.kv_heads, args.head_dim), dtype=DTYPE, pin_memory=True
        )
        self.query = torch.randn(
            (suffix_tokens, args.query_heads, args.head_dim), dtype=DTYPE, device="cuda"
        )
        self.compute = torch.cuda.current_stream()
        self.cache = PrefixCache(self.host_kv, self.device_kv)
        self.cache.offload().synchronize()
        self.expected = resident(self.query, self.reference)

    def strategies(self, group_sizes):
        yield "resident", self.prefix_tokens, partial(resident, self.query, self.device_kv)
        yield "bulk_restore", self.prefix_tokens, partial(self.cache.bulk_restore, self.query)
        for size in group_sizes:
            cache = PrefixCache(self.host_kv, self.device_kv, size)
            yield "grouped_restore", size, partial(cache.grouped_restore, self.query)
            yield "split_serial", size, partial(cache.split_serial, self.query)
            yield "split_overlap", size, partial(cache.split_overlap, self.query)

    def verify(self, mode, run, expected):
        """Clear the device prefix unless resident, then check one run against expected."""
        if mode != "resident":
            self.device_kv[:, :self.prefix_tokens].zero_()
        actual = run()
        torch.testing.assert_close(actual.to(expected.dtype), expected, **TOLERANCE)
        if mode != "resident" and not torch.equal(self.device_kv, self.reference):
            raise AssertionError("Restored KV differs from the original tensor")

    def measure(self, run):
        args = self.args
        for _ in range(args.warmup):
            run()
        self.compute.synchronize()

        if args.graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.compute):
                run()
            run = graph.replay

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(args.repeats):
            start.record(self.compute)
            run()
            end.record(self.compute)
            end.synchronize()
            times.append(start.elapsed_time(end))
        return {
            "p50_ms": statistics.median(times),
            "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        }

    def sweep(self):
        group_sizes = self.args.group_tokens
        base = {
            "prefix_tokens": self.prefix_tokens,
            "suffix_tokens": self.query.size(0),
            "prefix_bytes": self.host_kv.nbytes,
        }

        def emit(mode, group_tokens, measurements):
            print(json.dumps({
                **base, "mode": mode, "group_tokens": group_tokens, **measurements,
            }), flush=True)

        for group_tokens in dict.fromkeys([self.prefix_tokens, *group_sizes]):
            cache = PrefixCache(self.host_kv, self.device_kv, group_tokens)
            timing = self.measure(cache.offload)
            if not torch.equal(self.host_kv, self.reference[:, :self.prefix_tokens].cpu()):
                raise AssertionError("Offloaded prefix differs from the GPU source")
            emit("offload", group_tokens, timing)

        for mode, group_tokens, run in self.strategies(group_sizes):
            self.verify(mode, run, self.expected)
            timing = self.measure(run)
            if mode == "split_overlap":
                traced = TracedCache(self.host_kv, self.device_kv, group_tokens)
                timing["eager_trace_ms"] = traced.trace(self.query)
            emit(mode, group_tokens, timing)


def check_causal_reference():
    """Check bottom-right causal masking and a short final transfer group."""
    torch.manual_seed(4)
    args = SimpleNamespace(prefix_tokens=37, kv_heads=2, query_heads=8, head_dim=128)
    suffix_tokens = 11
    bench = PrefixBenchmark(args, suffix_tokens)

    # Use explicit FP32 grouped-query attention as an independent reference.
    heads_per_group = args.query_heads // args.kv_heads
    key, value = [
        tensor.float().repeat_interleave(heads_per_group, dim=1).transpose(0, 1)
        for tensor in bench.reference
    ]
    query = bench.query.float().transpose(0, 1)
    key_positions = torch.arange(key.size(1), device=query.device)
    query_positions = args.prefix_tokens + torch.arange(suffix_tokens, device=query.device)
    causal_mask = key_positions[None, :] <= query_positions[:, None]
    scores = (query @ key.transpose(-1, -2)) / math.sqrt(args.head_dim)
    expected = (scores.masked_fill(~causal_mask, -torch.inf).softmax(-1) @ value)
    expected = expected.transpose(0, 1)

    for mode, _, run in bench.strategies([16]):
        bench.verify(mode, run, expected)
    print("Explicit FP32 causal GQA reference passed for all modes")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-tokens", type=positive_int, default=32768)
    parser.add_argument("--suffix-tokens", type=positive_int, nargs="+", default=[1, 128, 512])
    parser.add_argument(
        "--group-tokens", type=positive_int, nargs="+", default=[4096, 8192, 16384]
    )
    parser.add_argument("--query-heads", type=positive_int, default=32)
    parser.add_argument("--kv-heads", type=positive_int, default=8)
    parser.add_argument("--head-dim", type=positive_int, default=128)
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--repeats", type=positive_int, default=30)
    parser.add_argument("--graph", action="store_true", help="Time CUDA Graph replay")
    parser.add_argument("--check", action="store_true", help="Run the FP32 reference check only")
    args = parser.parse_args()
    if args.check:
        check_causal_reference()
        return
    del args.check
    if args.query_heads % args.kv_heads:
        parser.error("Query heads must be a multiple of KV heads")
    if max(args.group_tokens) > args.prefix_tokens:
        parser.error("Group size must be at most the prefix length")
    torch.manual_seed(0)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "flashinfer": flashinfer.__version__,
        **vars(args),
    }), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for suffix_tokens in args.suffix_tokens:
            PrefixBenchmark(args, suffix_tokens).sweep()


if __name__ == "__main__":
    main()
