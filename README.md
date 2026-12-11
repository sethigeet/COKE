# COKE KV cache experiments

This project reproduces the prefix offload and restore experiments on hinton.
The benchmark uses PyTorch and FlashInfer to test one attention layer with a
contiguous KV prefix. [Results and methodology](results/RESULTS.md)

## Run on hinton via Rex

Use the existing Python environment at
`/home/geet/code/attention-bw/.venv/bin/python` if it is available. It has the
PyTorch and FlashInfer versions used for the archived runs. For a separate
environment, create a Python 3.12 virtual environment on hinton via Rex and
install [requirements.txt](requirements.txt) there. FlashInfer may compile CUDA
kernels on the first run, so the remote machine needs a compatible CUDA toolkit
and C++ build tools, including Ninja.

From the project root, stage the benchmark in a fresh directory on hinton.
These commands assume the Rex CLI, the `Hinton` host entry, and `jq` are
available locally.

```bash
session=$(rex -S Hinton new coke-prefix-offload --json | jq -er '.session_id')
remote_dir="/tmp/coke-prefix-$(date -u +%Y%m%dT%H%M%SZ)"
rex -S Hinton run -s "$session" --wait -- mkdir "$remote_dir"
rex cp -s "$session" -r benchmarks "Hinton:$remote_dir/"
rex cp -s "$session" requirements.txt "Hinton:$remote_dir/"
```

To bootstrap a separate environment on hinton, install the pinned dependencies
in the staged directory.

```bash
rex -S Hinton run -s "$session" -c "$remote_dir" --keep-open --wait \
  -- bash -c 'python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt'
```

Launch a smoke run and then the full sweep in the same Rex pane. Use the Python
path on hinton if you set up your own environment, such as `./.venv/bin/python`
for the environment above.

```bash
rex -S Hinton run -s "$session" -c "$remote_dir" --label Prefix-KV --keep-open --json \
  --env PYTHON=/home/geet/code/attention-bw/.venv/bin/python \
  -- bash -c 'bash benchmarks/run.sh smoke runs/smoke && exec bash benchmarks/run.sh suite runs/suite'
```

The smoke run checks a short final transfer group and exercises both eager and
CUDA Graph dispatch. The full sweep reproduces the four archived configurations.
The runner checks every restore mode against a resident FlashInfer result and
runs a separate FP32 causal attention check. Each results file contains run
metadata on the first line and one JSON record per benchmark configuration
afterward.

Copy the completed results directory back to the project. Use a fresh
destination for each run.

```bash
mkdir -p runs
local_run=$(mktemp -d runs/hinton.XXXXXX)
rex cp -s "$session" -r "Hinton:$remote_dir/runs/suite" "$local_run/"
```

For custom shapes, invoke
[benchmark_prefix_offload.py](benchmarks/benchmark_prefix_offload.py) with
`--help` in the same hinton Rex session. The archived measurements live under
[results/raw](results/raw). The runner writes new measurements to the output
directory you specify.
