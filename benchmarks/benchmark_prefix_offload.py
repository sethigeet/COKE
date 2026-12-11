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
from types import SimpleNamespace

import flashinfer
import torch


def attention(query, kv, causal, return_lse=False):
    return flashinfer.single_prefill_with_kv_cache(
        query, kv[0], kv[1], causal=causal, backend="fa2", return_lse=return_lse
    )


class PrefixBenchmark:
    def __init__(self, args, suffix_tokens):
        self.prefix_tokens = args.prefix_tokens
        kv_shape = (2, args.prefix_tokens + suffix_tokens, args.kv_heads, args.head_dim)
        self.reference = torch.randn(kv_shape, dtype=torch.float16, device="cuda")
        self.device_kv = self.reference.clone()
        self.host_kv = torch.empty(
            (2, args.prefix_tokens, args.kv_heads, args.head_dim),
            dtype=torch.float16,
            pin_memory=True,
        )
        self.query = torch.randn(
            (suffix_tokens, args.query_heads, args.head_dim),
            dtype=torch.float16,
            device="cuda",
        )
        self.compute = torch.cuda.current_stream()
        self.transfer = torch.cuda.Stream()
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.offload(args.prefix_tokens)
        self.end.synchronize()
        self.expected = attention(self.query, self.reference, causal=True)

    def groups(self, group_tokens):
        return [
            slice(start, min(start + group_tokens, self.prefix_tokens))
            for start in range(0, self.prefix_tokens, group_tokens)
        ]

    def offload(self, group_tokens):
        self.start.record(self.compute)
        with torch.cuda.stream(self.transfer):
            self.transfer.wait_event(self.start)
            for group in self.groups(group_tokens):
                for plane in range(2):
                    self.host_kv[plane, group].copy_(
                        self.reference[plane, group], non_blocking=True
                    )
            self.end.record(self.transfer)
        self.compute.wait_event(self.end)

    def restore(self, mode, groups, ready, trace=None):
        self.start.record(self.compute)
        if mode != "resident":
            with torch.cuda.stream(self.transfer):
                self.transfer.wait_event(self.start)
                for group, event in zip(groups, ready):
                    for plane in range(2):
                        self.device_kv[plane, group].copy_(
                            self.host_kv[plane, group], non_blocking=True
                        )
                    event.record(self.transfer)

        if mode in ("resident", "bulk_restore", "grouped_restore"):
            if mode != "resident":
                self.compute.wait_event(ready[-1])
            output = attention(self.query, self.device_kv, causal=True)
        else:
            if mode == "split_serial":
                self.compute.wait_event(ready[-1])
            if trace:
                trace["suffix_start"].record(self.compute)
            output, lse = attention(
                self.query, self.device_kv[:, self.prefix_tokens :], causal=True, return_lse=True
            )
            if trace:
                trace["suffix_end"].record(self.compute)
            for index, (group, event) in enumerate(zip(groups, ready)):
                if mode == "split_overlap":
                    self.compute.wait_event(event)
                if trace and index == 0:
                    trace["prefix_attention_start"].record(self.compute)
                part, part_lse = attention(
                    self.query, self.device_kv[:, group], causal=False, return_lse=True
                )
                # FlashInfer merges FP32 log-sum-exp state on the attention stream.
                flashinfer.merge_state_in_place(output, lse, part, part_lse)
        self.end.record(self.compute)
        return output

    def measure(self, run, args):
        for _ in range(args.warmup):
            run()
        self.end.synchronize()

        if args.graph:
            graph = torch.cuda.CUDAGraph()
            # Timing events inside capture cannot supply reliable elapsed times.
            # Use separate events around replay on the graph's launch stream.
            with torch.cuda.graph(graph, stream=self.compute):
                run()
            run = graph.replay
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
        else:
            start, end = self.start, self.end

        times = []
        for _ in range(args.repeats):
            if args.graph:
                start.record(self.compute)
            run()
            if args.graph:
                end.record(self.compute)
            end.synchronize()
            times.append(start.elapsed_time(end))
        return {
            "p50_ms": statistics.median(times),
            "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        }

    def run(self, args):
        base = {
            "prefix_tokens": self.prefix_tokens,
            "suffix_tokens": self.query.size(0),
            "prefix_bytes": self.host_kv.nbytes,
        }

        def emit(mode, group_tokens, measurements):
            print(json.dumps({
                **base, "mode": mode, "group_tokens": group_tokens, **measurements,
            }), flush=True)

        for group_tokens in dict.fromkeys([self.prefix_tokens, *args.group_tokens]):
            timing = self.measure(lambda: self.offload(group_tokens), args)
            if not torch.equal(self.host_kv, self.reference[:, :self.prefix_tokens].cpu()):
                raise AssertionError("Offloaded prefix differs from the GPU source")
            emit("offload", group_tokens, timing)

        configs = [("resident", self.prefix_tokens), ("bulk_restore", self.prefix_tokens)]
        configs.extend(
            (mode, group_tokens)
            for group_tokens in args.group_tokens
            for mode in ("grouped_restore", "split_serial", "split_overlap")
        )
        for mode, group_tokens in configs:
            groups = self.groups(group_tokens)
            ready = [torch.cuda.Event() for _ in groups]
            if mode != "resident":
                self.device_kv[:, :self.prefix_tokens].zero_()
            actual = self.restore(mode, groups, ready)
            torch.testing.assert_close(actual, self.expected, atol=0.001, rtol=0.005)
            if mode != "resident" and not torch.equal(self.device_kv, self.reference):
                raise AssertionError("Restored KV differs from the original tensor")
            timing = self.measure(lambda: self.restore(mode, groups, ready), args)

            if mode == "split_overlap":
                trace = {
                    name: torch.cuda.Event(enable_timing=True)
                    for name in ("suffix_start", "suffix_end", "prefix_attention_start")
                }
                traced_ready = [torch.cuda.Event(enable_timing=True) for _ in groups]
                self.restore(mode, groups, traced_ready, trace)
                self.end.synchronize()
                timing["eager_trace_ms"] = {
                    name: self.start.elapsed_time(event)
                    for name, event in {
                        **trace, "first_group_ready": traced_ready[0],
                        "last_group_ready": traced_ready[-1], "done": self.end,
                    }.items()
                }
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

    for mode in ("resident", "bulk_restore", "grouped_restore", "split_serial", "split_overlap"):
        if mode != "resident":
            bench.device_kv[:, :args.prefix_tokens].zero_()
        groups = bench.groups(args.prefix_tokens if mode == "bulk_restore" else 16)
        actual = bench.restore(mode, groups, [torch.cuda.Event() for _ in groups])
        torch.testing.assert_close(actual.float(), expected, atol=0.001, rtol=0.005)
    print("Explicit FP32 causal GQA reference passed for all modes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-tokens", type=int, default=32768)
    parser.add_argument("--suffix-tokens", type=int, nargs="+", default=[1, 128, 512])
    parser.add_argument("--group-tokens", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--query-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--graph", action="store_true", help="Time CUDA Graph replay")
    parser.add_argument("--check", action="store_true", help="Run the FP32 reference check only")
    args = parser.parse_args()
    if args.check:
        check_causal_reference()
        return
    del args.check
    if min(args.prefix_tokens, *args.suffix_tokens, *args.group_tokens,
           args.query_heads, args.kv_heads, args.head_dim, args.repeats) <= 0:
        parser.error("Token counts, head counts, head dimension and repeats must be positive")
    if args.warmup < 1:
        parser.error("At least one warmup is required")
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
            PrefixBenchmark(args, suffix_tokens).run(args)


if __name__ == "__main__":
    main()
