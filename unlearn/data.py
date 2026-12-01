"""CIFAR-10 loading and forget / retain / test splits."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from unlearn.config import RunConfig

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)
EVAL_TRANSFORM = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
)


def split_indices(
    labels: Sequence[int],
    task: str,
    seed: int,
    forget_class: int,
    forget_fraction: float,
) -> tuple[list[int], list[int]]:
    """Split training image indices into (forget, retain).

    task "class":  forget = every image with label == forget_class.
    task "random": forget = a random forget_fraction of all images (fixed by seed).
    """
    labels = np.asarray(labels)
    n = len(labels)
    if task == "class":
        is_forget = labels == forget_class
    elif task == "random":
        rng = np.random.default_rng(seed)
        is_forget = np.zeros(n, dtype=bool)
        is_forget[rng.choice(n, size=round(n * forget_fraction), replace=False)] = True
    else:
        raise ValueError(f"unknown task {task!r}")
    all_idx = np.arange(n)
    return all_idx[is_forget].tolist(), all_idx[~is_forget].tolist()


def take(indices: list[int], limit: int | None, seed: int) -> list[int]:
    """Keep at most `limit` indices, picked at random (fixed by seed)."""
    if limit is None or len(indices) <= limit:
        return indices
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(indices, size=limit, replace=False).tolist())


def load_cifar10(root: str, train: bool, transform: transforms.Compose) -> Dataset:
    return datasets.CIFAR10(root=root, train=train, download=True, transform=transform)


def get_loaders(cfg: RunConfig) -> dict[str, DataLoader]:
    """Return a dict of DataLoaders.

    For training (augmented, shuffled): "train" (forget + retain), "forget", "retain".
    For evaluation (no augmentation):   "forget_eval", "retain_eval", "test".
    If cfg.subset is set, each split keeps at most that many images.
    """
    train_aug = load_cifar10(cfg.data_dir, True, TRAIN_TRANSFORM)
    train_plain = load_cifar10(cfg.data_dir, True, EVAL_TRANSFORM)
    test_set = load_cifar10(cfg.data_dir, False, EVAL_TRANSFORM)

    forget, retain = split_indices(
        train_aug.targets, cfg.task, cfg.seed, cfg.forget_class, cfg.forget_fraction
    )
    forget = take(forget, cfg.subset, cfg.seed)
    retain = take(retain, cfg.subset, cfg.seed)
    test = take(list(range(len(test_set))), cfg.subset, cfg.seed)

    generator = torch.Generator().manual_seed(cfg.seed)

    def loader(ds: Dataset, idx: list[int], shuffle: bool) -> DataLoader:
        return DataLoader(
            Subset(ds, idx),
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if shuffle else None,
        )

    return {
        "train": loader(train_aug, sorted(forget + retain), True),
        "forget": loader(train_aug, forget, True),
        "retain": loader(train_aug, retain, True),
        "forget_eval": loader(train_plain, forget, False),
        "retain_eval": loader(train_plain, retain, False),
        "test": loader(test_set, test, False),
    }
