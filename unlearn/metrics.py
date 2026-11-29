"""Accuracy of a model on a data split."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Percent of images in loader that the model labels correctly (0-100)."""
    raise NotImplementedError("metrics.accuracy is not written yet")
