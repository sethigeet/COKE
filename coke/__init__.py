"""Prefix transfers and cached causal inference."""

from .benchmark import benchmark, capture
from .functional import Config, Request, register_strategy
from .prefix import PrefixCache, resident
from .storage import Prefix


def attach(model, **kwargs):
    from .transformers import attach as attach_model

    return attach_model(model, **kwargs)


__all__ = [
    "Config",
    "Prefix",
    "PrefixCache",
    "Request",
    "attach",
    "benchmark",
    "capture",
    "register_strategy",
    "resident",
]
