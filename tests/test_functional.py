import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from coke import Config, Prefix, Request
from coke.functional import scaled_dot_product_attention


class Functional(unittest.TestCase):
    def test_streaming(self):
        torch.manual_seed(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        q, k, v = [
            torch.randn(1, h, 23, 64, device=device, dtype=dtype) for h in (4, 2, 2)
        ]
        prefix = Prefix(
            [torch.stack((k[0, :, :18].transpose(0, 1), v[0, :, :18].transpose(0, 1)))]
        )
        expected = sdpa(q, k, v, is_causal=True, enable_gqa=True, scale=0.08)
        for buffers in (1, 2, 3):
            request = Request(
                prefix,
                Config(group_tokens=4, storage="streaming", staging_buffers=buffers),
            )
            self.assertEqual(
                sum(t.size(1) for t in request.workspace.slots), buffers * 4
            )
            pieces = []
            for start, end in ((18, 21), (21, 23)):
                pieces.append(
                    scaled_dot_product_attention(
                        q[:, :, start:end],
                        k[:, :, start:end],
                        v[:, :, start:end],
                        is_causal=True,
                        layer_idx=0,
                        cache=request,
                        scale=0.08,
                    )
                )
            torch.testing.assert_close(
                torch.cat(pieces, 2), expected[:, :, 18:], atol=0.003, rtol=0.005
            )

    def test_native_and_guards(self):
        t = torch.randn(1, 1, 3, 8)
        torch.testing.assert_close(scaled_dot_product_attention(t, t, t), sdpa(t, t, t))
        with self.assertRaises(ValueError):
            Config(storage="streaming", retain=True)
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(t, t, t, cache=object(), attn_mask=t)

    def test_pipeline_crosses_layer_boundary(self):
        # Five groups, including a short tail, shifts the next layer's slot zero.
        prefix = Prefix([torch.full((2, 18, 1, 4), float(i)) for i in range(3)])
        for buffers in (1, 2, 3, 8):
            request = Request(
                prefix,
                Config(
                    group_tokens=4,
                    storage="streaming",
                    staging_buffers=buffers,
                    prefetch_policy="group_pipeline",
                ),
            )
            w = request.workspace
            for layer in range(3):
                w.start(layer)
                for i, group in enumerate(w.groups):
                    actual = w.take(layer, i)
                    torch.testing.assert_close(actual, prefix.layers[layer][:, group])
                    w.release(layer, i)
                    self.assertLessEqual(len(w.pending), min(5, buffers))
                    if layer < 2 and i == 5 - min(5, buffers):
                        self.assertIn((layer + 1, 0), w.pending)
            self.assertFalse(w.pending)

    def test_policy_guards(self):
        for kwargs in (
            {"prefetch_policy": "invalid"},
            {"prefetch_policy": "group_pipeline"},
            {
                "prefetch_policy": "group_pipeline",
                "storage": "streaming",
                "prefetch": True,
            },
        ):
            with self.assertRaises(ValueError):
                Config(**kwargs)
