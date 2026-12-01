
"""Membership inference attack (MIA): loss-based evaluation of forgetting."""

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
    """Return balanced attack accuracy (0-100).

    A score near 50 indicates chance-level discrimination.
    The threshold is estimated from the evaluated samples.
    """
    was_training = model.training
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="none")

    def collect_losses(loader: DataLoader) -> torch.Tensor:
        all_losses = []

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                losses = criterion(outputs, labels)

                all_losses.append(losses.cpu())

        if not all_losses:
            raise ValueError("MIA requires non-empty datasets")

        return torch.cat(all_losses)

    try:
        forget_losses = collect_losses(forget_loader)
        test_losses = collect_losses(test_loader)

        threshold = (
            forget_losses.mean() + test_losses.mean()
        ) / 2

        forget_correct = (
            forget_losses < threshold
        ).float().mean().item()

        test_correct = (
            test_losses >= threshold
        ).float().mean().item()

        balanced_accuracy = (
            forget_correct + test_correct
        ) / 2

        attack_accuracy = max(
            balanced_accuracy,
            1 - balanced_accuracy,
        )

        return attack_accuracy * 100

    finally:
        model.train(was_training)
