# Prefix KV latency and memory from 32K to 1M tokens

[Llama 3.1 8B](#llama-31-8b) · [Qwen2.5 0.5B Instruct](#qwen25-05b-instruct) · [Method and definitions](#method-and-definitions)

**Streaming kept incremental GPU memory flat** at 284.6 MiB for Llama and 71.2 MiB for Qwen. At 1M, bulk restore used 8,400.6 MiB and 1,086.6 MiB respectively. On Llama this amounts to a 96.6% reduction in incremental allocation. Model weights and host KV still occupy memory.

At Llama’s native 128K limit, bulk prefetch took 780.30 ms and the group pipeline took 823.94 ms. The pipeline saved 948 MiB of incremental GPU memory. At 512K with tiled KV, split took 3.4% less time than bulk prefetch. Three replays per case give limited evidence for small differences.

**57 of 60 cases passed.** All three Llama split schedules at 1M failed the logit check on 12 of 128,256 values each. Their timings are diagnostic only. All native-prefix cases passed.

## Reading the tables

- **Native** means the model computed the entire prefix from random token IDs. **Tiled** means the benchmark repeated cached KV beyond the configured model limit. These rows measure transfer and suffix attention costs. They cannot establish long-context model quality.
- **Bulk** restores a whole layer on demand. **Bulk prefetch** begins loading the following layer before current attention. **Split** overlaps current-layer copies and attention. **Split prefetch** also starts the next layer after the last merge. **Pipeline** starts next-layer copies as individual slots become free.
- Times are milliseconds. Memory is in MiB, including host and prefill tables. Total context includes 1,024 new tokens. The host pool reserved 16,384 MiB in every run. A dash means a full prefix was never built at that length.

## Llama 3.1 8B

Configured limit of 131,072 tokens. [Raw measurements](raw/long-llama.jsonl)

### Median cached forward time (ms)

| Total | Prefix | Bulk | Bulk prefetch | Split | Split prefetch | Pipeline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | Native | 372.09 | 299.52 | 299.42 | 294.24 | 295.56 |
| 64K | Native | 646.68 | 458.61 | 476.19 | 465.57 | 465.04 |
| 128K | Native | 1,210.23 | 780.30 | 835.40 | 823.39 | 823.94 |
| 256K | Tiled | 2,300.42 | 1,555.94 | 1,561.34 | 1,564.41 | 1,565.85 |
| 512K | Tiled | 4,602.43 | 3,135.05 | 3,029.28 | 3,054.89 | 3,055.17 |
| 1M | Tiled | 9,780.32 | 6,232.90 | 5,975.39 **FAIL** | 6,033.09 **FAIL** | 6,034.54 **FAIL** |

### Prefix construction and host memory

Logical KV counts every layer. Host KV counts distinct blocks used within the pinned pool. These values are shared by all five schedules at each length.

| Total | Tokens | Prefix tokens | Logical KV | Host KV | Build ms | Build GPU peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 32,768 | 31,744 | 3,968.00 | 3,968.00 | 8,223.89 | 22,905.88 |
| 64K | 65,536 | 64,512 | 8,064.00 | 8,064.00 | 21,753.50 | 30,770.75 |
| 128K | 131,072 | 130,048 | 16,256.00 | 16,256.00 | 62,442.49 | 30,122.63 |
| 256K | 262,144 | 261,120 | 32,640.00 | 16,320.00 | — | — |
| 512K | 524,288 | 523,264 | 65,408.00 | 16,352.00 | — | — |
| 1M | 1,048,576 | 1,047,552 | 130,944.00 | 16,368.00 | — | — |

The original 128K prefill exhausted GPU memory. The successful retry copied each layer to the host during prefill. This changed the construction method and explains why the 128K build peak is lower than the 64K peak.

### GPU memory by schedule (MiB)

Extra is peak allocated minus starting allocation. Staging is part of that peak. Reserved includes unused allocator capacity.

| Total | Schedule | Start | Peak | Extra | Peak reserved | Staging |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | Bulk | 15,325.63 | 15,790.27 | 464.63 | 16,110.00 | 124.00 |
| 32K | Bulk prefetch | 15,333.76 | 15,798.39 | 464.63 | 16,130.00 | 124.00 |
| 32K | Split | 15,341.88 | 15,626.52 | 284.63 | 15,894.00 | 32.00 |
| 32K | Split prefetch | 15,350.01 | 15,634.64 | 284.63 | 15,914.00 | 32.00 |
| 32K | Pipeline | 15,358.13 | 15,642.77 | 284.63 | 15,934.00 | 32.00 |
| 64K | Bulk | 15,366.26 | 16,086.89 | 720.63 | 16,594.00 | 252.00 |
| 64K | Bulk prefetch | 15,374.38 | 16,095.02 | 720.63 | 16,614.00 | 252.00 |
| 64K | Split | 15,382.51 | 15,667.14 | 284.63 | 15,994.00 | 32.00 |
| 64K | Split prefetch | 15,390.63 | 15,675.27 | 284.63 | 16,014.00 | 32.00 |
| 64K | Pipeline | 15,398.76 | 15,683.39 | 284.63 | 16,034.00 | 32.00 |
| 128K | Bulk | 15,325.63 | 16,558.27 | 1,232.63 | 17,262.00 | 508.00 |
| 128K | Bulk prefetch | 15,333.76 | 16,566.39 | 1,232.63 | 17,282.00 | 508.00 |
| 128K | Split | 15,341.88 | 15,626.52 | 284.63 | 15,894.00 | 32.00 |
| 128K | Split prefetch | 15,350.01 | 15,634.64 | 284.63 | 15,914.00 | 32.00 |
| 128K | Pipeline | 15,358.13 | 15,642.77 | 284.63 | 15,934.00 | 32.00 |
| 256K | Bulk | 15,325.63 | 17,582.27 | 2,256.63 | 18,798.00 | 1,020.00 |
| 256K | Bulk prefetch | 15,333.76 | 17,590.39 | 2,256.63 | 18,818.00 | 1,020.00 |
| 256K | Split | 15,341.88 | 15,626.52 | 284.63 | 15,894.00 | 32.00 |
| 256K | Split prefetch | 15,350.01 | 15,634.64 | 284.63 | 15,914.00 | 32.00 |
| 256K | Pipeline | 15,358.13 | 15,642.77 | 284.63 | 15,934.00 | 32.00 |
| 512K | Bulk | 15,366.26 | 19,670.89 | 4,304.63 | 21,938.00 | 2,044.00 |
| 512K | Bulk prefetch | 15,374.38 | 19,679.02 | 4,304.63 | 21,958.00 | 2,044.00 |
| 512K | Split | 15,382.51 | 15,667.14 | 284.63 | 15,994.00 | 32.00 |
| 512K | Split prefetch | 15,390.63 | 15,675.27 | 284.63 | 16,014.00 | 32.00 |
| 512K | Pipeline | 15,398.76 | 15,683.39 | 284.63 | 16,034.00 | 32.00 |
| 1M | Bulk | 15,325.63 | 23,726.27 | 8,400.63 | 28,014.00 | 4,092.00 |
| 1M | Bulk prefetch | 15,333.76 | 23,734.39 | 8,400.63 | 28,034.00 | 4,092.00 |
| 1M | Split | 15,341.88 | 15,626.52 | 284.63 | 15,894.00 | 32.00 |
| 1M | Split prefetch | 15,350.01 | 15,634.64 | 284.63 | 15,914.00 | 32.00 |
| 1M | Pipeline | 15,358.13 | 15,642.77 | 284.63 | 15,934.00 | 32.00 |

### Individual replays and logit checks

Replay times are in ms. Max error is the largest absolute difference in last-position logits. The failed logit count includes every value outside the combined tolerance.

| Total | Schedule | Run 1 | Run 2 | Run 3 | Max error | Failed logits | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | Bulk | 370.50 | 372.24 | 372.09 | 0.015625 | 0 | Pass |
| 32K | Bulk prefetch | 285.92 | 299.52 | 301.66 | 0.015625 | 0 | Pass |
| 32K | Split | 293.24 | 299.42 | 300.08 | 0.017578 | 0 | Pass |
| 32K | Split prefetch | 273.83 | 294.24 | 295.75 | 0.017578 | 0 | Pass |
| 32K | Pipeline | 278.71 | 295.56 | 296.42 | 0.017578 | 0 | Pass |
| 64K | Bulk | 646.68 | 646.45 | 646.76 | 0.023438 | 0 | Pass |
| 64K | Bulk prefetch | 446.05 | 458.61 | 467.99 | 0.023438 | 0 | Pass |
| 64K | Split | 475.33 | 476.19 | 476.69 | 0.015625 | 0 | Pass |
| 64K | Split prefetch | 459.20 | 465.57 | 465.80 | 0.015625 | 0 | Pass |
| 64K | Pipeline | 457.75 | 465.04 | 466.14 | 0.015625 | 0 | Pass |
| 128K | Bulk | 1,207.07 | 1,210.23 | 1,210.50 | 0.035156 | 0 | Pass |
| 128K | Bulk prefetch | 787.89 | 780.30 | 778.54 | 0.035156 | 0 | Pass |
| 128K | Split | 837.68 | 835.40 | 835.34 | 0.027344 | 0 | Pass |
| 128K | Split prefetch | 823.63 | 823.16 | 823.39 | 0.027344 | 0 | Pass |
| 128K | Pipeline | 823.89 | 824.73 | 823.94 | 0.027344 | 0 | Pass |
| 256K | Bulk | 2,304.63 | 2,298.21 | 2,300.42 | 0.000000 | 0 | Pass |
| 256K | Bulk prefetch | 1,555.94 | 1,565.09 | 1,547.71 | 0.000000 | 0 | Pass |
| 256K | Split | 1,561.71 | 1,561.34 | 1,559.62 | 0.050781 | 0 | Pass |
| 256K | Split prefetch | 1,564.45 | 1,564.07 | 1,564.41 | 0.050781 | 0 | Pass |
| 256K | Pipeline | 1,565.16 | 1,565.85 | 1,566.05 | 0.050781 | 0 | Pass |
| 512K | Bulk | 4,648.05 | 4,597.00 | 4,602.43 | 0.000000 | 0 | Pass |
| 512K | Bulk prefetch | 3,160.30 | 3,129.95 | 3,135.05 | 0.000000 | 0 | Pass |
| 512K | Split | 3,044.36 | 3,029.13 | 3,029.28 | 0.101562 | 0 | Pass |
| 512K | Split prefetch | 3,054.77 | 3,054.89 | 3,055.69 | 0.101562 | 0 | Pass |
| 512K | Pipeline | 3,053.87 | 3,055.72 | 3,055.17 | 0.101562 | 0 | Pass |
| 1M | Bulk | 9,773.62 | 9,815.78 | 9,780.32 | 0.000000 | 0 | Pass |
| 1M | Bulk prefetch | 6,317.84 | 6,221.30 | 6,232.90 | 0.000000 | 0 | Pass |
| 1M | Split | 5,993.09 | 5,975.39 | 5,964.63 | 0.144531 | 12 | **FAIL** |
| 1M | Split prefetch | 6,033.09 | 6,033.49 | 6,032.03 | 0.144531 | 12 | **FAIL** |
| 1M | Pipeline | 6,032.91 | 6,034.54 | 6,034.96 | 0.144531 | 12 | **FAIL** |

## Qwen2.5 0.5B Instruct

Configured limit of 32,768 tokens. [Raw measurements](raw/long-qwen.jsonl)

### Median cached forward time (ms)

| Total | Prefix | Bulk | Bulk prefetch | Split | Split prefetch | Pipeline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | Native | 38.63 | 24.27 | 27.30 | 27.12 | 25.86 |
| 64K | Tiled | 70.26 | 46.61 | 47.86 | 46.38 | 44.74 |
| 128K | Tiled | 133.30 | 86.64 | 92.42 | 92.50 | 90.34 |
| 256K | Tiled | 262.94 | 172.01 | 176.86 | 177.40 | 176.68 |
| 512K | Tiled | 519.67 | 349.24 | 348.31 | 352.75 | 354.50 |
| 1M | Tiled | 1,050.87 | 706.58 | 718.51 | 718.43 | 725.33 |

### Prefix construction and host memory

Logical KV counts every layer. Host KV counts distinct blocks used within the pinned pool. These values are shared by all five schedules at each length.

| Total | Tokens | Prefix tokens | Logical KV | Host KV | Build ms | Build GPU peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 32,768 | 31,744 | 372.00 | 372.00 | 834.42 | 2,440.91 |
| 64K | 65,536 | 64,512 | 756.00 | 756.00 | — | — |
| 128K | 131,072 | 130,048 | 1,524.00 | 1,524.00 | — | — |
| 256K | 262,144 | 261,120 | 3,060.00 | 3,060.00 | — | — |
| 512K | 524,288 | 523,264 | 6,132.00 | 6,132.00 | — | — |
| 1M | 1,048,576 | 1,047,552 | 12,276.00 | 12,276.00 | — | — |

### GPU memory by schedule (MiB)

Extra is peak allocated minus starting allocation. Staging is part of that peak. Reserved includes unused allocator capacity.

| Total | Schedule | Start | Peak | Extra | Peak reserved | Staging |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | Bulk | 959.54 | 1,054.18 | 94.63 | 1,134.00 | 15.50 |
| 32K | Bulk prefetch | 968.67 | 1,063.30 | 94.63 | 1,156.00 | 15.50 |
| 32K | Split | 977.79 | 1,048.96 | 71.17 | 1,146.00 | 4.00 |
| 32K | Split prefetch | 986.92 | 1,058.09 | 71.17 | 1,168.00 | 4.00 |
| 32K | Pipeline | 996.04 | 1,067.21 | 71.17 | 1,190.00 | 4.00 |
| 64K | Bulk | 1,005.17 | 1,131.80 | 126.63 | 1,288.00 | 31.50 |
| 64K | Bulk prefetch | 1,014.29 | 1,140.93 | 126.63 | 1,310.00 | 31.50 |
| 64K | Split | 1,023.42 | 1,094.59 | 71.17 | 1,256.00 | 4.00 |
| 64K | Split prefetch | 1,032.54 | 1,103.71 | 71.17 | 1,278.00 | 4.00 |
| 64K | Pipeline | 1,041.67 | 1,112.84 | 71.17 | 1,300.00 | 4.00 |
| 128K | Bulk | 1,050.79 | 1,241.43 | 190.63 | 1,494.00 | 63.50 |
| 128K | Bulk prefetch | 1,059.92 | 1,250.55 | 190.63 | 1,516.00 | 63.50 |
| 128K | Split | 1,069.04 | 1,140.21 | 71.17 | 1,366.00 | 4.00 |
| 128K | Split prefetch | 1,078.17 | 1,149.34 | 71.17 | 1,388.00 | 4.00 |
| 128K | Pipeline | 1,087.29 | 1,158.46 | 71.17 | 1,410.00 | 4.00 |
| 256K | Bulk | 1,096.42 | 1,415.05 | 318.63 | 1,796.00 | 127.50 |
| 256K | Bulk prefetch | 1,105.54 | 1,424.18 | 318.63 | 1,818.00 | 127.50 |
| 256K | Split | 1,114.67 | 1,185.84 | 71.17 | 1,476.00 | 4.00 |
| 256K | Split prefetch | 1,123.79 | 1,194.96 | 71.17 | 1,498.00 | 4.00 |
| 256K | Pipeline | 1,132.92 | 1,204.09 | 71.17 | 1,520.00 | 4.00 |
| 512K | Bulk | 1,142.04 | 1,716.68 | 574.63 | 2,290.00 | 255.50 |
| 512K | Bulk prefetch | 1,151.17 | 1,725.80 | 574.63 | 2,312.00 | 255.50 |
| 512K | Split | 1,160.29 | 1,231.46 | 71.17 | 1,586.00 | 4.00 |
| 512K | Split prefetch | 1,169.42 | 1,240.59 | 71.17 | 1,608.00 | 4.00 |
| 512K | Pipeline | 1,178.54 | 1,249.71 | 71.17 | 1,630.00 | 4.00 |
| 1M | Bulk | 1,187.67 | 2,274.30 | 1,086.63 | 3,168.00 | 511.50 |
| 1M | Bulk prefetch | 1,196.79 | 2,283.43 | 1,086.63 | 3,190.00 | 511.50 |
| 1M | Split | 1,205.92 | 1,277.09 | 71.17 | 1,696.00 | 4.00 |
| 1M | Split prefetch | 1,215.04 | 1,286.21 | 71.17 | 1,718.00 | 4.00 |
| 1M | Pipeline | 1,224.17 | 1,295.34 | 71.17 | 1,740.00 | 4.00 |

### Individual replays and logit checks

Replay times are in ms. Max error is the largest absolute difference in last-position logits. The failed logit count includes every value outside the combined tolerance.

| Total | Schedule | Run 1 | Run 2 | Run 3 | Max error | Failed logits | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | Bulk | 38.73 | 38.58 | 38.63 | 0.015625 | 0 | Pass |
| 32K | Bulk prefetch | 23.21 | 24.27 | 27.47 | 0.015625 | 0 | Pass |
| 32K | Split | 27.02 | 27.30 | 28.60 | 0.024414 | 0 | Pass |
| 32K | Split prefetch | 25.66 | 27.12 | 28.13 | 0.024414 | 0 | Pass |
| 32K | Pipeline | 26.04 | 25.81 | 25.86 | 0.024414 | 0 | Pass |
| 64K | Bulk | 70.32 | 70.26 | 69.77 | 0.000000 | 0 | Pass |
| 64K | Bulk prefetch | 40.23 | 46.61 | 46.71 | 0.000000 | 0 | Pass |
| 64K | Split | 45.14 | 47.86 | 50.41 | 0.025391 | 0 | Pass |
| 64K | Split prefetch | 43.69 | 46.38 | 51.34 | 0.025391 | 0 | Pass |
| 64K | Pipeline | 44.62 | 44.74 | 50.33 | 0.025391 | 0 | Pass |
| 128K | Bulk | 135.44 | 133.30 | 132.82 | 0.000000 | 0 | Pass |
| 128K | Bulk prefetch | 76.99 | 86.64 | 88.79 | 0.000000 | 0 | Pass |
| 128K | Split | 88.39 | 92.42 | 92.45 | 0.031250 | 0 | Pass |
| 128K | Split prefetch | 85.87 | 92.50 | 92.74 | 0.031250 | 0 | Pass |
| 128K | Pipeline | 83.98 | 90.34 | 91.56 | 0.031250 | 0 | Pass |
| 256K | Bulk | 262.94 | 263.39 | 262.84 | 0.000000 | 0 | Pass |
| 256K | Bulk prefetch | 165.26 | 172.01 | 172.26 | 0.000000 | 0 | Pass |
| 256K | Split | 167.65 | 176.86 | 177.60 | 0.019531 | 0 | Pass |
| 256K | Split prefetch | 172.40 | 177.40 | 177.85 | 0.019531 | 0 | Pass |
| 256K | Pipeline | 164.90 | 176.69 | 176.68 | 0.019531 | 0 | Pass |
| 512K | Bulk | 519.67 | 519.58 | 520.20 | 0.000000 | 0 | Pass |
| 512K | Bulk prefetch | 336.50 | 349.24 | 351.29 | 0.000000 | 0 | Pass |
| 512K | Split | 338.84 | 348.31 | 359.72 | 0.020142 | 0 | Pass |
| 512K | Split prefetch | 339.93 | 352.75 | 358.15 | 0.020142 | 0 | Pass |
| 512K | Pipeline | 339.14 | 354.50 | 357.87 | 0.020142 | 0 | Pass |
| 1M | Bulk | 1,045.68 | 1,050.87 | 1,051.12 | 0.000000 | 0 | Pass |
| 1M | Bulk prefetch | 704.88 | 710.46 | 706.58 | 0.000000 | 0 | Pass |
| 1M | Split | 700.16 | 718.51 | 719.85 | 0.033203 | 0 | Pass |
| 1M | Split prefetch | 695.92 | 718.43 | 719.03 | 0.033203 | 0 | Pass |
| 1M | Pipeline | 707.69 | 725.33 | 727.57 | 0.033203 | 0 | Pass |

## Method and definitions

The [long-context runner](../benchmarks/benchmark_long.py) ran on Hinton’s NVIDIA RTX 6000 Ada Generation with PyTorch 2.11.0+cu130 and FP16 weights. Each case used one request, 4,096-token groups, two streaming slots, one eager warmup and three synchronized CUDA Graph replays. The median excludes prefix construction, input copies and graph capture. The schedules ran in the same order at each length.

GPU peaks include model weights, warmup, capture and replay. The starting allocation can change as workspaces persist across cases. Use the extra allocation to compare schedule overhead. PyTorch allocator metrics exclude some driver allocations. Build peak covers native prefill and snapshot packing separately.

Tiled cases repeat a 31,744-token seed prefix. When the logical KV exceeds the pool, several layers reuse the same host blocks. Each layer still transfers its entire logical prefix. The logit reference is native cached inference for native prefixes and bulk restore for tiled prefixes. The check allows an absolute error of 0.1 plus 2% of the reference magnitude. The 1M Llama results come from a standalone rerun that recorded all mismatches before exiting with a failed check.

[Reproduction instructions and run notes](RESULTS.md#long-context-sweep)
