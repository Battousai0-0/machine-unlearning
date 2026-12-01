"""Data split tests. A fake CIFAR-10 is used, so nothing is downloaded."""

import torch
from torch.utils.data import Dataset

from unlearn import data
from unlearn.config import RunConfig

LABELS = [i % 10 for i in range(1000)]  # 100 images per class


def test_class_task_forgets_every_image_of_the_class():
    forget, retain = data.split_indices(
        LABELS, "class", seed=0, forget_class=3, forget_fraction=0.01
    )
    assert len(forget) == 100
    assert all(LABELS[i] == 3 for i in forget)
    assert not any(LABELS[i] == 3 for i in retain)


def test_random_task_forgets_the_right_fraction():
    forget, retain = data.split_indices(
        LABELS, "random", seed=0, forget_class=3, forget_fraction=0.01
    )
    assert len(forget) == 10
    assert len(retain) == 990


def test_splits_do_not_overlap_and_cover_everything():
    for task in ("class", "random"):
        forget, retain = data.split_indices(
            LABELS, task, seed=1, forget_class=3, forget_fraction=0.05
        )
        assert not set(forget) & set(retain)
        assert sorted(forget + retain) == list(range(len(LABELS)))


def test_random_split_is_fixed_by_seed():
    a, _ = data.split_indices(
        LABELS, "random", seed=7, forget_class=3, forget_fraction=0.05
    )
    b, _ = data.split_indices(
        LABELS, "random", seed=7, forget_class=3, forget_fraction=0.05
    )
    c, _ = data.split_indices(
        LABELS, "random", seed=8, forget_class=3, forget_fraction=0.05
    )
    assert a == b
    assert a != c


class FakeCIFAR(Dataset):
    def __init__(self, n):
        self.targets = [i % 10 for i in range(n)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return torch.zeros(3, 32, 32), self.targets[i]


def test_get_loaders_keys_sizes_and_subset(monkeypatch):
    monkeypatch.setattr(
        data,
        "load_cifar10",
        lambda root, train, transform: FakeCIFAR(500 if train else 100),
    )
    cfg = RunConfig(task="class", subset=30, batch_size=8, num_workers=0)
    loaders = data.get_loaders(cfg)

    assert set(loaders) == {
        "train",
        "forget",
        "retain",
        "forget_eval",
        "retain_eval",
        "test",
    }
    sizes = {k: len(v.dataset) for k, v in loaders.items()}
    assert sizes["forget"] == sizes["forget_eval"] == 30
    assert sizes["retain"] == sizes["retain_eval"] == 30
    assert sizes["test"] == 30
    assert sizes["train"] == 60
    x, _ = next(iter(loaders["test"]))
    assert x.shape == (8, 3, 32, 32)
