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
