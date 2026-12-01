"""Run settings: one RunConfig describes one experiment run."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODELS = ("resnet18", "vit_small")
TASKS = ("class", "random")
METHODS = ("retrain", "finetune", "grad_ascent", "random_labels", "scrub", "sisa")


@dataclass
class RunConfig:
    # What to run
    model: str = "resnet18"
    task: str = "class"
    method: str = "finetune"
    seed: int = 0

    # Forget set
    forget_class: int = 3  # 3 = "cat" in CIFAR-10
    forget_fraction: float = 0.01  # used by the "random" task

    # Training of the original and retrained models
    epochs: int = 40
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4

    # Extra settings for the unlearning method (e.g. {"epochs": 5, "lr": 0.01})
    method_args: dict[str, Any] = field(default_factory=dict)

    # Small test: use only this many images per split (None = full data)
    subset: int | None = None

    # Paths and hardware
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results/runs"
    device: str = "auto"  # "auto", "cuda" or "cpu"
    num_workers: int = 2

    def __post_init__(self) -> None:
        check(
            self.model in MODELS, f"model must be one of {MODELS}, got {self.model!r}"
        )
        check(self.task in TASKS, f"task must be one of {TASKS}, got {self.task!r}")
        check(
            self.method in METHODS,
            f"method must be one of {METHODS}, got {self.method!r}",
        )
        check(0 <= self.forget_class <= 9, "forget_class must be between 0 and 9")
        check(0 < self.forget_fraction < 1, "forget_fraction must be between 0 and 1")
        check(
            self.subset is None or self.subset > 0,
            "subset must be a positive number or null",
        )

    @property
    def run_id(self) -> str:
        """Unique name of the run, used for the result file."""
        return f"{self.model}_{self.task}_{self.method}_seed{self.seed}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None
) -> RunConfig:
    """Read a YAML file, then apply "key=value" overrides from the command line."""
    values: dict[str, Any] = {}
    if path is not None:
        values = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in dataclasses.fields(RunConfig)}
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        check(bool(sep), f"override must look like key=value, got {item!r}")
        values[key.strip()] = yaml.safe_load(raw)
    unknown = set(values) - known
    check(not unknown, f"unknown config keys: {sorted(unknown)}")
    return RunConfig(**values)
