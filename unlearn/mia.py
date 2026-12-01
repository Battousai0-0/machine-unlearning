
"""Membership inference attack using loss-based logistic regression."""

from __future__ import annotations

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from torch import nn
from torch.utils.data import DataLoader


def mia_score(
    model: nn.Module,
    forget_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> float:
    """Return mean 5-fold MIA accuracy as a percentage.

    A score near 50 indicates chance-level discrimination.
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

        n_samples = min(len(forget_losses), len(test_losses))

        if n_samples < 5:
            raise ValueError(
                "MIA requires at least 5 samples per set"
            )

        generator = torch.Generator().manual_seed(0)

        if len(forget_losses) > n_samples:
            indices = torch.randperm(
                len(forget_losses), generator=generator
            )[:n_samples]
            forget_losses = forget_losses[indices]

        if len(test_losses) > n_samples:
            indices = torch.randperm(
                len(test_losses), generator=generator
            )[:n_samples]
            test_losses = test_losses[indices]

        features = torch.cat(
            [forget_losses, test_losses]
        ).reshape(-1, 1).numpy()

        labels = torch.cat(
            [
                torch.ones(n_samples, dtype=torch.long),
                torch.zeros(n_samples, dtype=torch.long),
            ]
        ).numpy()

        classifier = LogisticRegression(
            random_state=0,
            max_iter=1000,
        )

        scores = cross_val_score(
            classifier,
            features,
            labels,
            cv=5,
            scoring="accuracy",
        )

        return float(scores.mean() * 100)

    finally:
        model.train(was_training)
