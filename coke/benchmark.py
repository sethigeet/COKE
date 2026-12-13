"""End-to-end inference measurements with independent continuations."""

from statistics import median
from time import perf_counter

import torch

from .functional import Config
from .trace import Trace

MODES = (
    "native",
    "resident",
    "bulk_restore",
    "grouped_restore",
    "split_serial",
    "split_overlap",
)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time(device, fn):
    _sync(device)
    start = perf_counter()
    result = fn()
    _sync(device)
    return result, 1000 * (perf_counter() - start)


@torch.inference_mode()
def capture(adapter, prefix, input_ids):
    """Capture a fixed prefix, strategy and suffix shape. Replay overwrites the output."""
    if not input_ids.is_cuda:
        raise ValueError("CUDA Graphs require CUDA inputs")
    static = input_ids.clone()
    stream = torch.cuda.Stream(device=input_ids.device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            adapter.forward(static, prefix=prefix, logits_to_keep=1)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with adapter.session(prefix) as step, torch.cuda.graph(graph, stream=stream):
        output = step(static, 1)

    # The captured graph references fixed cache and workspace addresses.
    @torch.inference_mode()
    def replay(ids):
        if (
            ids.shape != static.shape
            or ids.dtype != static.dtype
            or ids.device != static.device
        ):
            raise ValueError("Graph input shape, dtype and device are fixed")
        static.copy_(ids)
        graph.replay()
        return output.logits

    replay.prefix_layers = prefix.layers
    replay.model = adapter.model
    return replay


@torch.inference_mode()
def benchmark(
    model,
    prefix_ids,
    suffix_ids,
    *,
    modes=MODES,
    group_tokens=(4096,),
    repeats=5,
    warmup=2,
    decode_tokens=0,
    streaming=False,
    prefetch=False,
    retain=False,
    graph=False,
    atol=0.1,
    rtol=0.02,
):
    """Measure last-token logits and greedy decode. Report synchronized wall times."""
    if repeats < 1 or warmup < 0 or decode_tokens < 0 or (graph and decode_tokens):
        raise ValueError(
            "Invalid iteration counts or decode requested with fixed suffix graph"
        )
    device = prefix_ids.device
    adapter = model.coke
    prefix, prefill = _time(device, lambda: adapter.prefill(prefix_ids))
    with adapter.mode("native", storage="full"):
        reference = (
            adapter.forward(suffix_ids, prefix=prefix, logits_to_keep=1)
            .logits.float()
            .cpu()
        )
    rows = []
    for mode in modes:
        groups = (
            (prefix.length,)
            if mode in ("native", "resident", "bulk_restore")
            else group_tokens
        )
        for group in groups:
            storage = "streaming" if streaming and mode == "split_overlap" else "full"
            config = Config(mode, group, storage, prefetch=prefetch, retain=retain)
            prefix.prepare("resident")
            _, offload = _time(device, lambda mode=mode: prefix.prepare(mode))
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            with adapter.mode(**vars(config)) as active:
                replay = capture(active, prefix, suffix_ids) if graph else None

                def run(replay=replay):
                    if replay:
                        return replay(suffix_ids)
                    return active.forward(
                        suffix_ids, prefix=prefix, logits_to_keep=1
                    ).logits

                actual = run().float().cpu()
                torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
                for _ in range(warmup):
                    run()
                times = [_time(device, run)[1] for _ in range(repeats)]
                ttft = median(
                    _time(device, lambda run=run: run().argmax(-1))[1]
                    for _ in range(repeats)
                )
                decode_rate = None
                if decode_tokens:
                    with active.session(prefix) as step:
                        first = step(suffix_ids, 1).logits.argmax(-1)

                        def decode(first=first):
                            token = first
                            for _ in range(decode_tokens):
                                token = step(token, 1).logits.argmax(-1)

                        _, elapsed = _time(device, decode)
                        decode_rate = decode_tokens * 1000 / elapsed
                    del step
                peak = (
                    torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None
                )
                windows = {}
                if device.type == "cuda" and prefix.offloaded:
                    trace = Trace()
                    with active.session(prefix, trace=trace) as diagnostic:
                        diagnostic(suffix_ids, 1)
                    windows = trace.report()
                    del diagnostic
                rows.append(
                    dict(
                        **vars(config),
                        prefix_tokens=prefix.length,
                        suffix_tokens=suffix_ids.size(1),
                        graph=graph,
                        prefill_ms=prefill,
                        offload_ms=offload if prefix.offloaded else 0,
                        cached_forward_ms=median(times),
                        cached_ttft_ms=ttft,
                        decode_tokens_per_s=decode_rate,
                        peak_gpu_bytes=peak,
                        **windows,
                        pinned_bytes=prefix.pinned_bytes,
                        max_logit_error=(actual - reference).abs().max().item(),
                    )
                )
                del replay, run
    return rows
