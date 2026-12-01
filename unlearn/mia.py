"""Membership inference attack (MIA): checks if a model still remembers the forget set."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


def mia_score(
    model: nn.Module,
    forget_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> float:
    """Attack accuracy (0-100) at telling forget images from unseen test images.

    About 50 means the attacker can only guess, which is the goal.
    """
    raise NotImplementedError("mia.mia_score is not written yet")
