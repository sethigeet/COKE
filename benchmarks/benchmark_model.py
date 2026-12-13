"""Benchmark a pretrained causal LM on reproducible token IDs."""

import argparse
import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import coke
from coke.benchmark import MODES, SCHEDULES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefix-tokens", type=int, default=1024)
    parser.add_argument("--suffix-tokens", type=int, nargs="+", default=[1, 128])
    parser.add_argument("--group-tokens", type=int, nargs="+", default=[4096])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--schedules", nargs="+", choices=SCHEDULES)
    parser.add_argument("--staging-buffers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--decode-tokens", type=int, default=0)
    for option in ("streaming", "prefetch", "retain", "graph"):
        parser.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    model = coke.attach(
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    print(
        json.dumps(
            {
                "args": vars(args),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(),
            }
        ),
        flush=True,
    )
    ids = torch.randint(
        model.config.vocab_size,
        (1, args.prefix_tokens + max(args.suffix_tokens)),
        device="cuda",
    )
    for size in args.suffix_tokens:
        kwargs = {
            k: v
            for k, v in vars(args).items()
            if k not in ("model", "prefix_tokens", "suffix_tokens")
        }
        for row in coke.benchmark(
            model,
            ids[:, : args.prefix_tokens],
            ids[:, args.prefix_tokens : args.prefix_tokens + size],
            **kwargs,
        ):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
