# COKE prefix KV inference

COKE lets you compare a model's own cached attention with GPU-resident
FlashInfer attention and four CPU prefix restore strategies on the same tokens.
It also provides a PyTorch functional API and a single-layer CUDA microbenchmark.

## Install

Use Python 3.12 and a CUDA-capable PyTorch build on Linux. For the archived
CUDA environment, install the pinned dependencies before installing the adapter.

```bash
python -m pip install -r requirements.txt
python -m pip install '.[models,cuda]'
python -m unittest discover -s tests
```

For CPU correctness tests, install `.[models]` alone. The CPU reference uses
FP32 scores and emulates staging without asynchronous transfers. FlashInfer is
imported only when executing CUDA attention. The adapter targets Transformers
5.9.0 and the CUDA tests use FP16.

## Compare the same model with and without offloading

```python
import torch
from transformers import AutoModelForCausalLM
import coke

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16, attn_implementation="sdpa"
).cuda().eval()
coke.attach(model, group_tokens=512)

# Substitute one unpadded tokenized prompt here.
ids = torch.randint(model.config.vocab_size, (1, 1090), device="cuda")
prefix_ids, suffix_ids = ids[:, :1025], ids[:, 1025:]
prefix = model.coke.prefill(prefix_ids)

with model.coke.mode("native"):
    baseline = model.coke.forward(suffix_ids, prefix=prefix, logits_to_keep=1).logits

with model.coke.mode("split_overlap", storage="streaming", prefetch_policy="group_pipeline"):
    with model.coke.session(prefix) as step:
        actual = step(suffix_ids, logits_to_keep=1).logits
        next_logits = step(actual.argmax(-1), logits_to_keep=1).logits

torch.testing.assert_close(actual, baseline, atol=0.1, rtol=0.02)
```

Each `forward` starts from the original prefix. A `session` appends successive
suffix chunks and decode tokens. Pass only new tokens to each step. The model
computes positions from the logical cache length. The adapter receives K after
rotary position encoding. Calling the original model outside the session still
uses its original attention backend. Use one session at a time per model on one
compute stream, with the model's CUDA device current. Backend selection is
model-wide. Use `step` inside its context only. The custom cache is internal to
the adapter and isn't a general-purpose cache for `generate()`.

The adapter accepts Llama and Qwen2 causal LMs with full causal attention,
batch size one, MHA or GQA, and uniform layer shapes on one device. Use eval
mode, no padding or custom masks, and sequences within the model context limit.
Training, sliding windows, sharded models and beam search are unsupported.

### Cache policies

- `native` starts a fresh Transformers DynamicCache from the prefix.
- `resident` uses FlashInfer with the prefix on GPU.
- `bulk_restore` and `grouped_restore` finish the copies before full attention.
- `split_serial` finishes the copies before computing separate suffix and prefix
  attention. `split_overlap` starts suffix attention while groups arrive.
  Both merge partial results with their log-sum-exp statistics.
- `storage="full"` shares one layer-sized staging area. `retain=True` keeps
  restored layers on GPU for later steps in that session. Otherwise each
  decode step reloads the prefix.
- `storage="streaming"` is specific to `split_overlap`. It rotates through
  `staging_buffers` group-sized slots (default two). A slot is reused after
  the last attention kernel reading its KV completes. The merge reads only
  partial attention outputs. Streaming excludes retention.
- `prefetch_policy="none"` (default) waits for the next layer to request KV.
  `"layer"` (also available as `prefetch=True`) starts the next layer's copies
  when the entire staging area is free. Bulk frees it after concatenating KV,
  before attention. Split frees it after the final merge.
- `prefetch_policy="group_pipeline"` requires streaming. Each released slot
  receives the next group in layer order, crossing the layer boundary while
  the current layer still computes. With two buffers, processing the
  penultimate group releases the first slot for the following layer.
  The final layer drains the queue. Each new decode step starts at layer zero.

Prefill builds the whole native GPU cache and packs a snapshot before offload.
Streaming bounds restore workspace only. It does not reduce prefill peak memory.
Call `prefix.prepare("split_overlap")` to offload ahead of time. Switching back
to native or resident moves the snapshot back to GPU. Keep only logits when
comparing memory, since model outputs include references to cache state.

## Compare transfer schedules

Use the same prefix snapshot and suffix for all schedules. Compare the two
bulk rows to measure layer prefetch, and the three split rows to isolate
when next-layer transfers start. All split rows overlap the current layer's
attention and transfers, including `split_sync`.

| Schedule | Attention | When next-layer transfers start |
| --- | --- | --- |
| `bulk_sync` | Full | On demand |
| `bulk_prefetch` | Full | Before current attention |
| `split_sync` | Streaming | On demand |
| `split_prefetch` | Streaming | After current layer's last merge |
| `split_pipeline` | Streaming | As each slot becomes available |

```bash
python benchmarks/benchmark_model.py --model meta-llama/Llama-3.1-8B \
    --prefix-tokens 31744 --suffix-tokens 1024 --group-tokens 4096 \
    --graph --warmup 5 --repeats 20 --staging-buffers 2 \
    --schedules bulk_sync bulk_prefetch split_sync split_prefetch split_pipeline
```

The Python API accepts the same names in `schedules=[...]`. Schedules replace
`--modes`, `--streaming`, `--prefetch` and `--retain`. For CUDA runs,
`staging_bytes` counts the allocated KV transfer slots in the diagnostic pass.
It excludes suffix KV, attention outputs, concatenation and model weights.
Use `peak_gpu_bytes` for the overall allocation. Each streaming slot holds up
to one group. Increasing the slot count trades memory for earlier prefetch.

## Model benchmark

```bash
python benchmarks/benchmark_model.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --prefix-tokens 1025 --suffix-tokens 1 65 --group-tokens 512 \
    --streaming --prefetch --decode-tokens 3 > model.jsonl
```

Use `--modes native resident split_overlap` to select modes. Replace
`--decode-tokens 3` with `--graph` for fixed-shape CUDA Graph replay.
The equivalent Python API returns a list of records.

```python
rows = coke.benchmark(model, prefix_ids, suffix_ids, group_tokens=[256, 512],
                      streaming=True, prefetch=True, decode_tokens=3)
```

The CLI writes metadata followed by one JSON record per configuration.
Each run checks final-position logits against native cached inference before
timing. Latencies are synchronized wall times. Prefill includes snapshot packing.
Offload includes pinned allocation. Cached forward and greedy first-token
latency exclude prefill and offload. Eager timings include session setup and
backend selection. Graph timings include the input copy and replay, excluding
capture. Peak GPU allocation covers model and cache during the configuration,
including warmup and graph setup. Pinned bytes count the prefix alone.
Copy and overlap windows are CUDA event intervals from a separate eager pass,
even for graph rows. They can include launch gaps and do not measure hardware
utilization. The [single-layer results](results/RESULTS.md) isolate kernel costs.

For direct graph use, call `replay = coke.capture(model.coke, prefix, suffix_ids)`
inside the chosen mode. `replay(new_ids)` returns last-position logits for the
fixed prefix and input shape. Clone the result to keep it across replays.
Keep model weights unchanged until the graph is discarded.

## Custom PyTorch decoders

Build a `coke.Prefix` from one contiguous tensor per layer, each shaped
`[2, prefix_tokens, kv_heads, head_dim]` with K first. Create one request per
continuation. Pass the same request through all layers in order on every step.

```python
from coke.functional import scaled_dot_product_attention

request = coke.Request(coke.Prefix(layers), coke.Config(group_tokens=4096))
with torch.inference_mode():
    out = scaled_dot_product_attention(
        q, k, v, cache=request, layer_idx=0, is_causal=True, enable_gqa=True
    )
```

Q, K and V are new tokens only in `[1, heads, tokens, head_dim]` after position
encoding. With `cache=None` the function delegates directly to PyTorch SDPA.
The caller then handles KV concatenation and causal alignment. Register new
strategies with `@coke.register_strategy("name")` on a function accepting
`(query, suffix_kv, workspace, layer_idx, scale)` and returning token-major
attention output. See [functional.py](coke/functional.py).

## Single-layer CUDA API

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
