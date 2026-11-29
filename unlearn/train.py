"""Shared training loop. Trains the original and retrained models and saves checkpoints."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from unlearn.config import RunConfig


def load_or_train(
    kind: str, cfg: RunConfig, loaders: dict[str, DataLoader], device: torch.device
) -> tuple[nn.Module, float]:
    """Return (model, train_seconds) for kind "original" or "retrained".

    "original"  is trained on loaders["train"] (all data).
    "retrained" is trained on loaders["retain"] only.
    A saved checkpoint is loaded if it exists; otherwise the model is trained and saved.
    """
    raise NotImplementedError("train.load_or_train is not written yet")
