"""CIFAR-10 loading and forget / retain / test splits."""

from __future__ import annotations

from collections.abc import Sequence

from torch.utils.data import DataLoader

from unlearn.config import RunConfig


def split_indices(
    labels: Sequence[int], task: str, seed: int, forget_class: int, forget_fraction: float
) -> tuple[list[int], list[int]]:
    """Split training image indices into (forget, retain).

    task "class":  forget = every image with label == forget_class.
    task "random": forget = a random forget_fraction of all images (fixed by seed).
    """
    raise NotImplementedError("data.split_indices is not written yet")


def get_loaders(cfg: RunConfig) -> dict[str, DataLoader]:
    """Return a dict of DataLoaders.

    For training (augmented, shuffled): "train" (forget + retain), "forget", "retain".
    For evaluation (no augmentation):   "forget_eval", "retain_eval", "test".
    If cfg.subset is set, each split keeps at most that many images.
    """
    raise NotImplementedError("data.get_loaders is not written yet")
