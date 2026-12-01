"""Training and checkpoint tests with a tiny model and easy fake data."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from unlearn import models, train
from unlearn.config import RunConfig

CPU = torch.device("cpu")


def easy_loader(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=g)
    x = torch.randn(n, 3, 32, 32, generator=g) * 0.1 + y.view(-1, 1, 1, 1).float()
    return DataLoader(TensorDataset(x, y), batch_size=16)


def tiny_model(name=None, num_classes=10):
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, num_classes))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "get_model", tiny_model)
    cfg = RunConfig(epochs=2, lr=0.01, checkpoint_dir=str(tmp_path), device="cpu")
    loaders = {"train": easy_loader(64), "retain": easy_loader(32, seed=1)}
    return cfg, loaders


def accuracy(model, loader):
    model.eval()
    with torch.no_grad():
        return sum((model(x).argmax(1) == y).sum().item() for x, y in loader) / len(
            loader.dataset
        )


def test_train_model_learns_easy_data():
    model, loader = tiny_model(), easy_loader()
    train.train_model(model, loader, CPU, epochs=5, lr=0.01, log=False)
    assert accuracy(model, loader) > 0.9


def test_first_call_trains_and_saves_second_call_loads(setup, monkeypatch):
    cfg, loaders = setup
    model, seconds = train.load_or_train("original", cfg, loaders, CPU)
    path = train.checkpoint_path("original", cfg)
    assert path.exists()

    def should_not_train(*args, **kwargs):
        raise AssertionError("should load the checkpoint, not train again")

    monkeypatch.setattr(train, "train_model", should_not_train)
    loaded, loaded_seconds = train.load_or_train("original", cfg, loaders, CPU)
    assert loaded_seconds == seconds
    for a, b in zip(
        model.state_dict().values(), loaded.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b)


def test_each_kind_uses_its_own_loader(setup, monkeypatch):
    cfg, loaders = setup
    used = []
    monkeypatch.setattr(
        train, "train_model", lambda model, loader, *a, **k: used.append(loader)
    )
    train.load_or_train("original", cfg, loaders, CPU)
    train.load_or_train("retrained", cfg, loaders, CPU)
    assert used == [loaders["train"], loaders["retain"]]


def test_checkpoint_names():
    cfg = RunConfig(seed=2, checkpoint_dir="ck")
    assert train.checkpoint_path("original", cfg).name == "resnet18_seed2_original.pt"
    assert (
        train.checkpoint_path("retrained", cfg).name
        == "resnet18_class3_seed2_retrained.pt"
    )
    cfg = RunConfig(task="random", seed=2)
    assert (
        train.checkpoint_path("retrained", cfg).name
        == "resnet18_random0.01_seed2_retrained.pt"
    )


def test_unknown_kind_is_rejected(setup):
    cfg, loaders = setup
    with pytest.raises(ValueError):
        train.load_or_train("student", cfg, loaders, CPU)
