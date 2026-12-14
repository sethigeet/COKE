"""Cached suffix latency and memory, including an explicit over-limit KV stress test."""

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, DynamicCache

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import coke
from coke.benchmark import SCHEDULES


def reset():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


class HostSnapshot(DynamicCache):
    """Offload during a single native prefill, then serve one native reference pass."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.blocks = []

    def get_seq_length(self, layer_idx=0):
        return self.blocks[layer_idx].size(1) if layer_idx < len(self.blocks) else 0

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.get_seq_length(layer_idx) + query_length, 0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx < len(self.blocks):
            k, v = self.blocks[layer_idx].to(key_states.device, non_blocking=True)
            return tuple(
                torch.cat((t.transpose(0, 1).unsqueeze(0), new), dim=2)
                for t, new in ((k, key_states), (v, value_states))
            )
        kv = torch.stack(
            (key_states[0].transpose(0, 1), value_states[0].transpose(0, 1))
        )
        host = self.pool.narrow(0, layer_idx * kv.numel(), kv.numel()).view_as(kv)
        host.copy_(kv, non_blocking=True)
        self.blocks.append(host)
        return key_states, value_states


def snapshot(model, ids, pool):
    """Pack each native layer directly onto the host to avoid a second GPU cache."""
    if pool is not None and ids.size(1) > 65536:
        cache = HostSnapshot(pool)
        model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        return cache.blocks, cache
    cache = model(ids, use_cache=True, logits_to_keep=1).past_key_values
    layers = []
    for k, v, *_ in cache:
        kv = torch.stack((k[0].transpose(0, 1), v[0].transpose(0, 1)))
        if pool is None:
            host = torch.empty_like(kv, device="cpu")
        else:
            host = pool.narrow(0, len(layers) * kv.numel(), kv.numel()).view_as(kv)
        host.copy_(kv, non_blocking=True)
        layers.append(host)
    torch.cuda.synchronize()
    return layers, cache


def expand(layers, tokens, physical, pool):
    """Tile seed KV in time and cycle physical blocks across logical layers."""
    blocks = []
    for seed in layers[:physical]:
        size = seed.numel() // seed.size(1) * tokens
        block = pool.narrow(0, len(blocks) * size, size).view(
            2, tokens, *seed.shape[2:]
        )
        for start in range(0, tokens, seed.size(1)):
            view = block[:, start : start + seed.size(1)]
            view.copy_(seed[:, : view.size(1)])
        blocks.append(block)
    return [blocks[i % len(blocks)] for i in range(len(layers))]


def measure(adapter, prefix, ids, schedule, args):
    mode, policy = SCHEDULES[schedule]
    reset()
    baseline = torch.cuda.memory_allocated()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with adapter.mode(
        mode,
        storage="full" if mode == "bulk_restore" else "streaming",
        prefetch_policy=policy,
        group_tokens=args.group_tokens,
        staging_buffers=2,
    ):
        with torch.cuda.stream(stream):
            warm = adapter.forward(ids, prefix=prefix, logits_to_keep=1)
            staging = sum(
                t.nbytes for t in warm.past_key_values.request.workspace.slots
            )
            expected = warm.logits.float().cpu()
            del warm
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with adapter.session(prefix) as step, torch.cuda.graph(graph, stream=stream):
            output = step(ids, 1)
        times = []
        for _ in range(args.repeats):
            start = perf_counter()
            graph.replay()
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
        logits = output.logits.float().cpu()
        torch.testing.assert_close(logits, expected, atol=0.1, rtol=0.02)
        return logits, {
            "schedule": schedule,
            "times_ms": times,
            "median_ms": statistics.median(times),
            "staging_bytes": staging,
            "gpu_baseline": baseline,
            "gpu_peak": torch.cuda.max_memory_allocated(),
            "gpu_reserved_peak": torch.cuda.max_memory_reserved(),
        }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--contexts", type=int, nargs="+", required=True)
    parser.add_argument("--suffix", type=int, default=1024)
    parser.add_argument("--group-tokens", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--host-gib", type=int, default=16)
    args = parser.parse_args()
    if min(args.group_tokens, args.suffix, args.host_gib, args.repeats) < 1:
        parser.error("Sizes and repeats must be positive")
    if min(args.contexts) <= args.suffix:
        parser.error("Each total context must include at least one prefix token")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = coke.attach(
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    limit = model.config.max_position_embeddings
    seed_length = min(limit, 32768) - args.suffix
    if seed_length < 1:
        parser.error("Suffix must fit within the seed context")
    config = model.config
    head_dim = (
        getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads
    )
    bytes_per_token = 2 * 2 * config.num_key_value_heads * head_dim
    for total in args.contexts:
        blocks = config.num_hidden_layers if total <= limit else 1
        required = (total - args.suffix) * bytes_per_token * blocks
        if required > args.host_gib << 30:
            parser.error(
                f"Context {total} needs at least {(required + (1 << 30) - 1) >> 30} GiB of host KV"
            )
    ids = torch.randint(model.config.vocab_size, (1, limit), device="cuda")
    suffix = ids[:, -args.suffix :]
    print(
        json.dumps(
            {
                "args": vars(args),
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "limit": limit,
            }
        ),
        flush=True,
    )
    pool = torch.empty((args.host_gib << 30) // 2, dtype=torch.float16, pin_memory=True)
    failures = []
    for total in args.contexts:
        tokens = total - args.suffix
        real = total <= limit
        reset()
        start = perf_counter()
        seed, native = snapshot(
            model, ids[:, : tokens if real else seed_length], pool if real else None
        )
        build_peak = torch.cuda.max_memory_allocated()
        build_ms = (perf_counter() - start) * 1000
        if real:
            layers = seed
            reference = (
                model(suffix, past_key_values=native, use_cache=True, logits_to_keep=1)
                .logits.float()
                .cpu()
            )
        else:
            reference = None
        del native
        if not real:
            layer_bytes = seed[0].nbytes // seed_length * tokens
            count = max(1, (args.host_gib << 30) // layer_bytes)
            layers = expand(seed, tokens, count, pool)
        del seed
        prefix = coke.Prefix(layers)
        # The snapshot was packed directly into pinned memory, so start in
        # the state normally reached by Prefix.prepare after a device copy.
        prefix.device = ids.device
        prefix.offloaded = True
        prefix.owner = model.coke
        info = {
            "context": total,
            "real": real,
            "build_peak": build_peak if real else None,
            "build_ms": build_ms if real else None,
            "logical_bytes": sum(t.nbytes for t in layers),
            "pinned_bytes": sum(t.nbytes for t in set(layers)),
        }
        for schedule in SCHEDULES:
            result, row = measure(model.coke, prefix, suffix, schedule, args)
            if reference is None:
                reference = result
            mismatches = (
                (~torch.isclose(result, reference, atol=0.1, rtol=0.02)).sum().item()
            )
            if mismatches:
                failures.append((total, schedule, mismatches))
            row.update(mismatches=mismatches, logit_count=result.numel())
            print(
                json.dumps(
                    dict(**info, **row, error=(result - reference).abs().max().item())
                ),
                flush=True,
            )
        del prefix, layers
    if failures:
        raise SystemExit(f"Logit checks failed (context, schedule, count): {failures}")


if __name__ == "__main__":
    main()
