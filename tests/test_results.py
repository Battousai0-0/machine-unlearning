"""Result tests: each part must give the right kind of result, not only run.

A test is skipped while the part it checks is not written yet.
"""

import copy
import importlib
import pkgutil

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from unlearn import methods, metrics, mia, models, train
from unlearn.config import METHODS as METHOD_NAMES
from unlearn.config import RunConfig

CPU = torch.device("cpu")

for module in pkgutil.iter_modules(methods.__path__):
    importlib.import_module(f"unlearn.methods.{module.name}")
WRITTEN_METHODS = sorted(methods.METHODS)


def call_or_skip(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError:
        pytest.skip(f"{fn.__module__}.{fn.__name__} is not written yet")


# ---------- MIA ----------


def loss_loader(losses: torch.Tensor) -> DataLoader:
    """Loader whose cross-entropy loss (label 0) on nn.Identity equals `losses`."""
    logits = torch.stack(
        [torch.zeros_like(losses), torch.log(torch.expm1(losses).clamp_min(1e-12))], 1
    )
    labels = torch.zeros(len(losses), dtype=torch.long)
    return DataLoader(TensorDataset(logits, labels), batch_size=512)


def trained_model_losses(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Losses like a real trained model: members near 0, non-members mostly low with a long tail."""
    g = torch.Generator().manual_seed(seed)
    members = torch.empty(5000).exponential_(50.0, generator=g)
    low = torch.empty(8000).exponential_(20.0, generator=g)
    tail = torch.empty(2000).exponential_(0.4, generator=g)
    non_members = torch.cat([low, tail])
    return members, non_members[torch.randperm(len(non_members), generator=g)]


def test_mia_finds_a_model_that_remembers():
    members, non_members = trained_model_losses()
    score = call_or_skip(
        mia.mia_score,
        nn.Identity(),
        loss_loader(members),
        loss_loader(non_members),
        CPU,
    )
    assert score > 65, (
        f"attack is too weak: {score:.1f}% (a good attack gets about 70%)"
    )


def test_mia_is_near_50_when_nothing_to_find():
    _, non_members = trained_model_losses()
    half = len(non_members) // 2
    score = call_or_skip(
        mia.mia_score,
        nn.Identity(),
        loss_loader(non_members[:half]),
        loss_loader(non_members[half:]),
        CPU,
    )
    assert 45 <= score <= 55, (
        f"both sets have the same losses, so the score should be about 50, got {score:.1f}%"
    )


# ---------- Accuracy ----------


def test_accuracy_counts_correct_predictions():
    logits = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [2.0, 0.0]])
    labels = torch.tensor([0, 0, 1, 1, 1])  # 4 of 5 are right
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    assert call_or_skip(metrics.accuracy, nn.Identity(), loader, CPU) == pytest.approx(
        80.0
    )


# ---------- Unlearning methods ----------


def tiny_model(name=None, num_classes=10):
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, num_classes))


def toy_loaders(seed: int = 1234) -> dict[str, DataLoader]:
    """3 easy classes of small fake images. The forget set is class 0."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(3, 3 * 8 * 8, generator=g) * 0.35
    x = torch.cat(
        [centers[c] + torch.randn(150, 3 * 8 * 8, generator=g) for c in range(3)]
    ).view(-1, 3, 8, 8)
    y = torch.arange(3).repeat_interleave(150)
    is_test = torch.arange(len(y)) % 5 == 0
    x_train, y_train = x[~is_test], y[~is_test]
    forget = y_train == 0

    def loader(xs, ys, shuffle):
        gen = torch.Generator().manual_seed(seed) if shuffle else None
        return DataLoader(
            TensorDataset(xs, ys), batch_size=32, shuffle=shuffle, generator=gen
        )

    return {
        "train": loader(x_train, y_train, True),
        "forget": loader(x_train[forget], y_train[forget], True),
        "retain": loader(x_train[~forget], y_train[~forget], True),
        "forget_eval": loader(x_train[forget], y_train[forget], False),
        "retain_eval": loader(x_train[~forget], y_train[~forget], False),
        "test": loader(x[is_test], y[is_test], False),
    }


def percent_correct(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    with torch.no_grad():
        right = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    return 100 * right / len(loader.dataset)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(models, "get_model", tiny_model)
    cfg = RunConfig(device="cpu", epochs=3, lr=0.05, batch_size=32, forget_class=0)
    loaders = toy_loaders()
    torch.manual_seed(0)
    original = train.train_model(
        tiny_model(), loaders["train"], CPU, epochs=10, lr=0.05, log=False
    )
    return cfg, loaders, original


def run_method(name, cfg, original):
    torch.manual_seed(0)
    return methods.get_method(name)(copy.deepcopy(original), toy_loaders(), cfg, CPU)


def test_method_names_match_the_config():
    unknown = set(WRITTEN_METHODS) - set(METHOD_NAMES)
    assert not unknown, (
        f"register methods with a name from config.METHODS, unknown: {unknown}"
    )


@pytest.mark.parametrize(
    "name",
    WRITTEN_METHODS or [pytest.param("none", marks=pytest.mark.skip("no method yet"))],
)
def test_method_keeps_retain_and_does_not_remember_more(name, setup):
    cfg, loaders, original = setup
    unlearned = run_method(name, cfg, original)

    assert isinstance(unlearned, nn.Module), "unlearn() must return the model"
    x, _ = next(iter(loaders["test"]))
    assert unlearned(x).shape == original(x).shape, "the output shape must not change"

    before_retain = percent_correct(original, loaders["retain_eval"])
    after_retain = percent_correct(unlearned, loaders["retain_eval"])
    assert after_retain >= before_retain - 15, (
        f"retain accuracy fell from {before_retain:.0f}% to {after_retain:.0f}%"
    )

    before_forget = percent_correct(original, loaders["forget_eval"])
    after_forget = percent_correct(unlearned, loaders["forget_eval"])
    assert after_forget <= before_forget, (
        f"forget accuracy went up from {before_forget:.0f}% to {after_forget:.0f}%"
    )


@pytest.mark.parametrize(
    "name",
    WRITTEN_METHODS or [pytest.param("none", marks=pytest.mark.skip("no method yet"))],
)
def test_method_gives_the_same_result_with_the_same_seed(name, setup):
    cfg, _, original = setup
    first = run_method(name, cfg, original).state_dict()
    second = run_method(name, cfg, original).state_dict()
    for key in first:
        assert torch.equal(first[key], second[key]), (
            f"different result for the same seed in {key!r}"
        )
