import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

import coke

MODES = (
    "native",
    "resident",
    "bulk_restore",
    "grouped_restore",
    "split_serial",
    "split_overlap",
)


class Models(unittest.TestCase):
    def test_decoders(self):
        torch.manual_seed(123)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        for config, cls in [
            (LlamaConfig, LlamaForCausalLM),
            (Qwen2Config, Qwen2ForCausalLM),
        ]:
            model = cls(
                config(
                    hidden_size=256,
                    intermediate_size=320,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    vocab_size=97,
                )
            )
            model = coke.attach(
                model.to(device=device, dtype=dtype).eval(), group_tokens=4
            )
            ids = torch.randint(97, (1, 15), device=device)
            expected = model(ids).logits.detach()[:, 11:]
            prefix = model.coke.prefill(ids[:, :11])
            original = model.config._attn_implementation
            cases = [
                (mode, {"prefetch": True, "retain": mode == "grouped_restore"})
                for mode in MODES
            ]
            for policy in ("none", "layer", "group_pipeline"):
                cases.append(
                    (
                        "split_overlap",
                        {"storage": "streaming", "prefetch_policy": policy},
                    )
                )
            cases.append(("native", {}))
            for mode, opts in cases:
                with (
                    self.subTest(model=cls.__name__, mode=mode, options=opts),
                    model.coke.mode(mode, **opts),
                ):
                    with model.coke.session(prefix) as step:
                        logits = torch.cat(
                            [step(ids[:, 11:14]).logits, step(ids[:, 14:]).logits], 1
                        )
                    torch.testing.assert_close(
                        logits,
                        expected,
                        atol=0.003 if device == "cuda" else 1e-5,
                        rtol=0.01,
                    )
                    self.assertEqual(model.config._attn_implementation, original)

    def test_schedules(self):
        from coke.benchmark import SCHEDULES

        model = coke.attach(
            LlamaForCausalLM(
                LlamaConfig(
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    vocab_size=97,
                )
            ).eval(),
            storage="streaming",
            prefetch_policy="group_pipeline",
        )
        ids = torch.randint(97, (1, 14))
        rows = coke.benchmark(
            model,
            ids[:, :11],
            ids[:, 11:],
            schedules=SCHEDULES,
            group_tokens=[4],
            warmup=0,
            repeats=1,
            decode_tokens=1,
        )
        self.assertEqual([row["schedule"] for row in rows], list(SCHEDULES))
        self.assertEqual(
            [row["prefetch_policy"] for row in rows],
            ["none", "layer", "none", "layer", "group_pipeline"],
        )
        self.assertEqual(model.coke.config.policy, "group_pipeline")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_replay(self):
        model = coke.attach(
            LlamaForCausalLM(
                LlamaConfig(
                    hidden_size=256,
                    intermediate_size=320,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    vocab_size=97,
                )
            )
            .half()
            .cuda()
            .eval(),
            storage="streaming",
            group_tokens=4,
            prefetch_policy="group_pipeline",
        )
        ids = torch.randint(97, (1, 21), device="cuda")
        prefix = model.coke.prefill(ids[:, :17])
        replay = coke.capture(model.coke, prefix, ids[:, 17:])
        for suffix in (ids[:, 17:], ids[:, 2:6]):
            expected = model(torch.cat((ids[:, :17], suffix), 1)).logits[:, -1:]
            torch.testing.assert_close(replay(suffix), expected, atol=0.003, rtol=0.01)
