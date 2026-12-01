"""Shared training loop. Trains the original and retrained models and saves checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from unlearn import models
from unlearn.config import RunConfig
from unlearn.utils import Timer, set_seed

KINDS = {"original": "train", "retrained": "retain"}  # kind -> loader it trains on


def train_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    log: bool = True,
) -> nn.Module:
    """Train with SGD and a cosine learning rate. Methods can reuse this for fine-tuning."""
    model.to(device).train()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                out = model(x)
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        scheduler.step()
        if log:
            print(
                f"  epoch {epoch}/{epochs}  loss {loss_sum / max(total, 1):.4f}  "
                f"acc {100 * correct / max(total, 1):.2f}%"
            )
    return model


def checkpoint_path(kind: str, cfg: RunConfig) -> Path:
    """original depends on model + seed; retrained also depends on what was forgotten."""
    if kind == "original":
        name = f"{cfg.model}_seed{cfg.seed}_original.pt"
    else:
        forgot = (
            f"class{cfg.forget_class}"
            if cfg.task == "class"
            else f"random{cfg.forget_fraction:g}"
        )
        name = f"{cfg.model}_{forgot}_seed{cfg.seed}_retrained.pt"
    return Path(cfg.checkpoint_dir) / name


def load_or_train(
    kind: str, cfg: RunConfig, loaders: dict[str, DataLoader], device: torch.device
) -> tuple[nn.Module, float]:
    """Return (model, train_seconds) for kind "original" or "retrained".

    "original"  is trained on loaders["train"] (all data).
    "retrained" is trained on loaders["retain"] only.
    A saved checkpoint is loaded if it exists; otherwise the model is trained and saved.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}, got {kind!r}")
    path = checkpoint_path(kind, cfg)
    model = models.get_model(cfg.model)

    if path.exists():
        saved = torch.load(path, map_location=device)
        model.load_state_dict(saved["state_dict"])
        print(f"[{kind}] loaded {path}")
        return model.to(device), saved["train_seconds"]

    print(f"[{kind}] training on '{KINDS[kind]}' for {cfg.epochs} epochs")
    set_seed(cfg.seed)
    with Timer() as t:
        train_model(
            model,
            loaders[KINDS[kind]],
            device,
            cfg.epochs,
            cfg.lr,
            cfg.momentum,
            cfg.weight_decay,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "train_seconds": t.seconds,
            "config": cfg.to_dict(),
        },
        tmp,
    )
    tmp.replace(path)
    print(f"[{kind}] saved {path} ({t.seconds:.0f}s)")
    return model, t.seconds
