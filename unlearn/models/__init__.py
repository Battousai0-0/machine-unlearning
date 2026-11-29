"""Model registry: get_model("resnet18") or get_model("vit_small")."""

from __future__ import annotations

from torch import nn


def get_model(name: str, num_classes: int = 10) -> nn.Module:
    """Return a new, untrained model. name is "resnet18" or "vit_small"."""
    raise NotImplementedError("models.get_model is not written yet")
