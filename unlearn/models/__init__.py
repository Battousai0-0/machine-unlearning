"""Model registry: get_model("resnet18") or get_model("vit_small")."""

from __future__ import annotations

from collections.abc import Callable

from torch import nn

from unlearn.models.resnet import resnet18
from unlearn.models.vit import vit_small

MODELS: dict[str, Callable[[int], nn.Module]] = {
    "resnet18": resnet18,
    "vit_small": vit_small,
}


def get_model(name: str, num_classes: int = 10) -> nn.Module:
    """Return a new, untrained model. name is "resnet18" or "vit_small"."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {sorted(MODELS)}")
    return MODELS[name](num_classes)
