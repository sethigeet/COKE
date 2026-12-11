#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ( "$1" != suite && "$1" != smoke ) ]]; then
    printf 'Usage: %s {suite|smoke} NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

mode=$1
output_dir=$2
benchmark_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON:-python3}

# Refuse to reuse an existing directory so old results cannot be overwritten.
mkdir -p -- "$(dirname -- "$output_dir")"
mkdir -- "$output_dir"

run() {
    local name=$1
    shift
    printf 'Running %s\n' "$name"
    "$python_bin" "$benchmark_dir/benchmark_prefix_offload.py" "$@" > "$output_dir/$name.partial"
    mv -- "$output_dir/$name.partial" "$output_dir/$name"
}

run correctness.log --check

if [[ "$mode" == smoke ]]; then
    smoke_args=(--prefix-tokens 1025 --suffix-tokens 1 65 --group-tokens 512 --repeats 5)
    run smoke-eager.jsonl "${smoke_args[@]}"
    run smoke-graph.jsonl "${smoke_args[@]}" --graph
else
    primary_args=(--suffix-tokens 1 128 512 1024 --repeats 50)
    run prefix-32k-graph.jsonl "${primary_args[@]}" --graph
    run prefix-32k-eager.jsonl "${primary_args[@]}"
    run prefix-64k-graph.jsonl --prefix-tokens 65536 --suffix-tokens 128 512 1024 \
        --group-tokens 8192 16384 32768 --repeats 50 --graph
    run prefix-32k-small-groups.jsonl --suffix-tokens 128 512 1024 \
        --group-tokens 1024 2048 4096 --repeats 30 --graph
fi

printf 'Results saved in %s\n' "$output_dir"
