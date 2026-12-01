
"""Unit tests for membership inference attack."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from unlearn.mia import mia_score


def make_loader(logits, labels):
    dataset = TensorDataset(
        torch.tensor(logits, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=4)


def test_mia_identical_losses():
    model = nn.Identity()
    device = torch.device("cpu")

    forget_loader = make_loader([[2, 0]] * 20, [0] * 20)
    test_loader = make_loader([[2, 0]] * 20, [0] * 20)

    score = mia_score(
        model, forget_loader, test_loader, device
    )

    assert score == pytest.approx(50.0)


def test_mia_separable_losses():
    model = nn.Identity()
    device = torch.device("cpu")

    forget_loader = make_loader([[10, 0]] * 20, [0] * 20)
    test_loader = make_loader([[0, 10]] * 20, [0] * 20)

    score = mia_score(
        model, forget_loader, test_loader, device
    )

    assert score > 90.0


def test_mia_unequal_dataset_sizes():
    model = nn.Identity()
    device = torch.device("cpu")

    forget_loader = make_loader([[2, 0]] * 10, [0] * 10)
    test_loader = make_loader([[2, 0]] * 30, [0] * 30)

    score = mia_score(
        model, forget_loader, test_loader, device
    )

    assert score == pytest.approx(50.0)


def test_mia_restores_training_mode():
    model = nn.Identity()
    model.train()
    device = torch.device("cpu")

    loader = make_loader([[2, 0]] * 20, [0] * 20)

    mia_score(model, loader, loader, device)

    assert model.training


def test_mia_insufficient_samples():
    model = nn.Identity()
    device = torch.device("cpu")

    loader = make_loader([[2, 0]] * 4, [0] * 4)

    with pytest.raises(ValueError, match="at least 5"):
        mia_score(model, loader, loader, device)
