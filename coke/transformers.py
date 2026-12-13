"""Transformers 5.9 adapter for full causal Llama and Qwen2 decoders."""

from contextlib import contextmanager
from dataclasses import replace

import torch
from transformers import AttentionInterface, AttentionMaskInterface, DynamicCache

from .functional import Config, Request, scaled_dot_product_attention
from .storage import Prefix


class CokeCache(DynamicCache):
    """Track logical positions while leaving suffix accumulation to Request."""

    def __init__(self, request):
        super().__init__()
        self.request = request
        self.lengths = [request.workspace.prefix.length] * len(request.workspace.layers)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        self.lengths[layer_idx] += key_states.size(-2)
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        return self.lengths[layer_idx]

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.get_seq_length(layer_idx) + query_length, 0


def _mask(*, attention_mask=None, **kwargs):
    if attention_mask is not None:
        raise ValueError("COKE requires an unpadded sequence")


def _forward(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    coke_request,
    dropout=0.0,
    scaling=None,
    sliding_window=None,
    **kwargs,
):
    if module.training or sliding_window is not None:
        raise ValueError("Only full attention in eval mode is supported")
    out = scaled_dot_product_attention(
        query,
        key,
        value,
        attention_mask,
        dropout,
        True,
        scale=scaling,
        cache=coke_request,
        layer_idx=module.layer_idx,
    )
    return out.transpose(1, 2).contiguous(), None


def register():
    AttentionInterface.register("coke", _forward)
    AttentionMaskInterface.register("coke", _mask)


class Adapter:
    def __init__(self, model, config):
        if model.config.model_type not in ("llama", "qwen2") or getattr(
            model.config, "sliding_window", None
        ):
            raise ValueError("Expected a full-attention Llama or Qwen2 causal LM")
        register()
        self.model = model
        self.config = config

    @contextmanager
    def mode(self, strategy, **kwargs):
        previous = self.config
        if strategy != "split_overlap":
            kwargs.setdefault("storage", "full")
            if previous.policy == "group_pipeline":
                kwargs.setdefault("prefetch_policy", "none")
        if "prefetch" in kwargs:
            kwargs.setdefault("prefetch_policy", "none")
        if "prefetch_policy" in kwargs:
            kwargs.setdefault("prefetch", False)
        self.config = replace(previous, strategy=strategy, **kwargs)
        try:
            yield self
        finally:
            self.config = previous

    def check(self, ids):
        if self.model.training or ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
            raise ValueError("Use model.eval() and a single nonempty unpadded input")

    @torch.inference_mode()
    def prefill(self, input_ids):
        self.check(input_ids)
        cache = self.model(
            input_ids=input_ids, use_cache=True, logits_to_keep=1
        ).past_key_values
        prefix = Prefix(
            torch.stack((k[0].transpose(0, 1), v[0].transpose(0, 1)))
            for k, v, *_ in cache
        )
        prefix.owner = self
        return prefix

    @contextmanager
    def session(self, prefix, *, trace=None):
        """Reuse a continuation for decode. Backend selection is model-wide."""
        if prefix.owner is not self:
            raise ValueError("Prefix belongs to a different model")
        previous = self.model.config._attn_implementation
        kwargs = {}
        if self.config.strategy == "native":
            prefix.prepare("native")
            cache = DynamicCache()
            for i, (k, v) in enumerate(prefix.layers):
                cache.update(
                    k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), i
                )
        else:
            request = Request(prefix, self.config)
            request.workspace.trace = trace
            cache = CokeCache(request)
            kwargs["coke_request"] = request
            self.model.set_attn_implementation("coke")

        @torch.inference_mode()
        def step(input_ids, logits_to_keep=0):
            self.check(input_ids)
            return self.model(
                input_ids=input_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        try:
            yield step
        finally:
            if kwargs:
                self.model.set_attn_implementation(previous)

    def forward(self, input_ids, *, prefix, logits_to_keep=0):
        with self.session(prefix) as step:
            return step(input_ids, logits_to_keep)


def attach(model, **kwargs):
    model.coke = Adapter(model, Config(**kwargs))
    return model
