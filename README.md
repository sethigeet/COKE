# COKE KV prefix transfers

COKE copies a single layer's KV prefix between pinned CPU memory and a CUDA
buffer. Its prefill methods use FlashInfer to attend to one request. The
[benchmark](benchmarks/benchmark_prefix_offload.py) calls the same
[library methods](coke/prefix.py) and adds timing, tracing and correctness
checks. [Results and methodology](results/RESULTS.md)

## Use the library

Install from the project root with `python -m pip install .` in a CUDA-enabled
Python environment. The package imports as `coke`. For the tested dependency
versions, install [requirements.txt](requirements.txt) first.

This example uses the same FP16 layout as the experiments. In a model, supply
the layer's actual KV and suffix queries in place of the random tensors.

```python
import torch
from coke import PrefixCache

prefix, suffix = 32768, 1024
device_kv = torch.randn(2, prefix + suffix, 8, 128, device="cuda", dtype=torch.float16)
host_kv = torch.empty(2, prefix, 8, 128, pin_memory=True, dtype=device_kv.dtype)
query = torch.randn(suffix, 32, 128, device="cuda", dtype=device_kv.dtype)

cache = PrefixCache(host_kv, device_kv, group_tokens=4096)
cache.offload()
device_kv[:, :prefix].zero_()  # Simulate reusing the GPU prefix storage.
output = cache.split_overlap(query)  # [1024, 32, 128]
```

The host tensor's length defines the prefix. Both KV buffers are contiguous
`[2, tokens, kv_heads, head_dim]` tensors with K first and V second. The GPU
suffix must already contain the new tokens' KV. Supply one query per suffix
token, with a multiple of the KV head count. Omit `group_tokens` for a single
group. A shorter final group is supported.

| API                               | Work scheduled                                                             |
| --------------------------------- | -------------------------------------------------------------------------- |
| `cache.offload()`                 | Copy the prefix to CPU in groups and return a CUDA completion event.       |
| `cache.restore()`                 | Restore the prefix in groups for use by your own kernel.                   |
| `cache.bulk_restore(query)`       | Copy the whole prefix in one K and one V transfer, then attend once.       |
| `cache.grouped_restore(query)`    | Complete all groups, then attend once.                                     |
| `cache.split_serial(query)`       | Complete all groups, then compute and merge suffix and prefix attention.   |
| `cache.split_overlap(query)`      | Start suffix attention while copying, then merge each group as it arrives. |
| `coke.resident(query, device_kv)` | Run causal attention on already resident KV.                               |

Keep the cache and its buffers alive until GPU work completes. Use one cache
per in-flight request on the current stream of the KV tensor's CUDA device.
Subsequent work on that stream is ordered automatically. For CPU access, call
`cache.offload().synchronize()` before reading the host buffer. Keep the host
buffer unchanged during restore. The cache binds caller-owned buffers and
leaves allocation and eviction to the caller.
