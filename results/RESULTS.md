# Prefix KV offload and restore results

On hinton, group-wise restore lowered median single-layer latency by **26%**
for both the 32K and 64K prefixes with a 1,024-token suffix. A one-token suffix
had effectively the same latency with either restore strategy.

## Restore latency

Timings are in milliseconds and cover host-to-device restore through the end of
attention. Each row uses 50 timed iterations after five warmups. The overlapped
path uses 4,096-token groups for the 32K prefix and 8,192-token groups for the
64K prefix.

| Prefix | Dispatch | New tokens | Bulk p50 | Overlap p50 | Bulk p95 | Overlap p95 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 32,768 | Eager | 1 | 5.90 | 5.90 | 5.94 | 5.94 |
| 32,768 | Eager | 128 | 6.08 | 5.84 | 6.13 | 5.86 |
| 32,768 | Eager | 512 | 7.02 | 5.95 | 7.05 | 5.97 |
| 32,768 | Eager | 1,024 | 8.26 | 6.10 | 8.29 | 6.11 |
| 65,536 | CUDA Graph | 128 | 12.22 | 11.66 | 12.28 | 11.71 |
| 65,536 | CUDA Graph | 512 | 14.03 | 11.90 | 14.11 | 11.93 |
| 65,536 | CUDA Graph | 1,024 | 16.43 | 12.20 | 16.47 | 12.22 |

For the 32K prefix and 1,024 new tokens, the eager split-serial control took
8.37 ms median with the same 4,096-token groups and split attention. In one
eager overlap trace, attention on the first restored group began at 0.77 ms.
The last transfer group was ready at 5.77 ms, and attention completed at
6.09 ms.

The follow-up 32K CUDA Graph sweep with a 1,024-token suffix measured 6.03 ms
median with 1,024- and 2,048-token groups and 6.15 ms with 4,096-token groups.
For a 128-token suffix, 4,096-token groups gave the lowest median among those
three sizes at 5.88 ms. The serial controls show the extra overhead from
splitting into smaller groups.

## Offload latency

Isolated GPU-to-host bulk offload took about **7.6 ms** for the 128 MiB prefix
and **15.1 ms** for the 256 MiB prefix. Grouped copies did not improve offload
latency in these runs.

## Setup and scope

The December 11, 2026 runs used hinton's NVIDIA RTX 6000 Ada on PCIe 4.0 ×16
via Rex, PyTorch 2.11.0+cu130, and FlashInfer 0.6.11.post2 with its FA2 prefill
backend. The synthetic inputs had FP16 KV, 32 query heads, eight KV heads, and a
head dimension of 128.

The transfer stream copied prefix K and V from pinned host memory. In the
overlap path, the compute stream processed the GPU-resident suffix first, then
waited for each prefix group and merged partial attention states using FP32
log-sum-exp. The benchmark checked the round-trip KV bit-for-bit and compared
all attention modes against the resident FlashInfer result. A separate small,
uneven-prefix case passed an independent FP32 causal grouped-query attention
check.

These measurements cover a single layer and contiguous host KV. They do not
measure paged storage, simultaneous backup and restore, or serving time to first
token. A follow-up should compare the group-wise path against layer-wise
prefetch with paged KV and multiple layers.

## Archived runs

- [32K prefix, eager](raw/prefix-32k-eager.jsonl)
- [32K prefix, CUDA Graph](raw/prefix-32k-graph.jsonl)
- [64K prefix, CUDA Graph](raw/prefix-64k-graph.jsonl)
- [32K prefix, smaller groups with CUDA Graph](raw/prefix-32k-small-groups.jsonl)

Each JSONL file starts with the run metadata. Timing records use `p50_ms` and
`p95_ms`. The timestamps in `trace_ms` or `eager_trace_ms` come from a separate
eager diagnostic iteration, including in CUDA Graph runs.

## Layer and group prefetch on pretrained models

The [schedule benchmark](../README.md#compare-transfer-schedules) ran on
Hinton with FP16 weights, one 31,744-token prefix, 1,024 new tokens and
4,096-token groups. Each entry is median cached forward time in milliseconds
over 20 CUDA Graph replays after five warmups. This includes the model forward
and input copy, excluding initial prefill, offload and graph capture.

| Schedule | [Llama 3.1 8B](raw/pipeline-llama.jsonl) | [Qwen2.5 0.5B Instruct](raw/pipeline-qwen.jsonl) |
| --- | ---: | ---: |
| Bulk on demand | 370.11 | 39.93 |
| Bulk with layer prefetch | 309.27 | 31.15 |
| Split on demand | 311.16 | 32.34 |
| Split with layer prefetch | 316.84 | 32.45 |
| Split with group pipeline | 321.37 | 32.61 |

All split runs overlap transfers within each layer. They use two streaming
slots totaling 32 MiB on Llama and 4 MiB on Qwen, compared with 124 MiB and
15.5 MiB for bulk staging. These are staging allocations only. The group
pipeline used the same staging memory as the other split schedules. It did
not improve median latency over either split on demand or bulk prefetch
in this run. The schedules ran in a fixed order, so small differences may
reflect run-to-run variation. Each schedule passed the native cached
last-position logit check. Maximum absolute errors across schedules were
0.01661 on Llama and 0.02442 on Qwen.

In these raw files the legacy boolean `prefetch` records the CLI switch.
Use `schedule` and `prefetch_policy` for the actual transfer order. Subsequent
reporting also sets the row's boolean from the effective policy.

## Long-context sweep

[Full latency, memory and accuracy tables for all 60 cases](LONG_CONTEXT.md)

[Long-context runner](../benchmarks/benchmark_long.py) ·
[Llama 3.1 8B](raw/long-llama.jsonl) · [Qwen2.5 0.5B Instruct](raw/long-qwen.jsonl)

Run once per model on Hinton using the existing environment, for example

```bash
python benchmarks/benchmark_long.py --model meta-llama/Llama-3.1-8B \
    --contexts 32768 65536 131072 262144 524288 1048576 \
    --suffix 1024 --group-tokens 4096 --host-gib 16 --repeats 3 > llama.jsonl
```

Each total includes the final 1,024 tokens. The runner uses FP16 weights,
one eager warmup per schedule and three synchronized CUDA Graph replays
on fixed inputs. It excludes loading, building the prefix, graph capture
and input copies from replay latency. Schedules run in a fixed order.
Small differences between medians may be noise.

**Scope.** Rows with `real=true` use the model's native prefill of random
token IDs and check the final logits against native cached inference.
For prefixes up through 64K, the runner packs one layer at a time into pinned
memory after native prefill. Llama's 128K native prefill ran out of GPU memory
with that approach. The retry used native attention with a cache that copies
each layer directly to the host as it is produced and restores one layer at
a time for the native reference. The 128K build peak therefore measures a
different construction method. For rows beyond the configured limit (128K for Llama,
32K for Qwen), it tiles KV from a 31,744-token prefill and cycles host blocks
across layers when necessary. All layers still transfer and attend over the
full logical length. These rows check against bulk restore and measure
transfer and suffix computation only. They do not establish model quality
or the ability to build or store a unique million-token prefix.

**Memory.** The raw rows report bytes. Subtract `gpu_baseline` from
`gpu_peak` to compare incremental PyTorch allocation across schedules.
The starting allocation includes model weights and persistent workspaces
and can drift across schedules. The peak includes warmup, capture and replay.
`gpu_reserved_peak` also counts unused PyTorch allocator capacity. Neither
metric includes all driver allocations. `staging_bytes` counts only KV slots.
`build_peak` includes weights, native prefill and snapshot packing, and is
omitted for tiled KV. `pinned_bytes` counts the distinct KV blocks in the
16 GiB pinned pool reserved for each process. `logical_bytes` is the full
prefix size across layers and the KV payload transferred per replay.

### Interpretation

At 128K with a native Llama prefix, bulk prefetch took 780 ms and the group
pipeline took 824 ms. Their incremental GPU peaks were 1,233 and 285 MiB.
The native prefix occupied 15.88 GiB on the host. Building it with direct
layer offload peaked at 29.42 GiB of allocated GPU memory.

For Qwen at 1M with tiled KV, bulk prefetch took 707 ms and the pipeline
took 725 ms. Extra GPU allocation fell from 1,087 to 71 MiB. All Qwen rows
passed the reference check. Even with constant streaming space, host
storage and the per-forward transfer volume grow with context length.

The two bulk schedules share a staging allocation, and the three split
schedules share another. The bulk path additionally concatenates the
restored prefix with suffix KV. This accounts for the roughly twofold
growth in incremental allocation per additional byte of bulk staging.

**Llama 1M numerical exception.** The standalone rerun measured 6.23 s for
bulk prefetch and 6.03 s for the pipeline. Each split schedule exceeded
the reference tolerance on 12 of 128,256 last-position logits. The maximum
absolute error was 0.14453. These timings do not establish a speedup at
equivalent numerical accuracy. The runner checks absolute tolerance 0.1
plus relative tolerance 0.02 and exits with failure after recording all
schedules. Earlier rows used the same tolerances with fail-fast checks.
The archived Llama file combines separate runs after the prefill OOM and
the initial 1M check failure. All five 1M rows come from the same retry.
