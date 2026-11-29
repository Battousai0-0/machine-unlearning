"""Unlearning methods.

Each method lives in its own file (e.g. methods/finetune.py) and has this shape:

    def unlearn(model, loaders, cfg, device) -> model

It gets a copy of the original model and must return the unlearned model.
Settings for a method come from cfg.method_args.
"""

from __future__ import annotations

from collections.abc import Callable

METHODS: dict[str, Callable] = {}


def get_method(name: str) -> Callable:
    if name not in METHODS:
        raise NotImplementedError(f"method {name!r} is not written yet")
    return METHODS[name]
