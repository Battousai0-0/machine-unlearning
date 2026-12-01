"""Run one experiment: python -m unlearn.runner --config configs/default.yaml --set method=scrub seed=1

Steps (same as the methodology diagram):
  1. pick a run (config)    2. build splits    3. load or train the original and retrained models
  4. apply the method to a copy    5. evaluate    6. compare with retrained    7. save run JSON
"""

from __future__ import annotations

import argparse
import copy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from unlearn import data, methods, metrics, mia, train
from unlearn.config import RunConfig, load_config
from unlearn.utils import Timer, get_device, save_json, set_seed

EVAL_LOADERS = {"forget": "forget_eval", "retain": "retain_eval", "test": "test"}


def evaluate(
    model: nn.Module, loaders: dict[str, DataLoader], device: torch.device
) -> dict[str, float]:
    scores = {
        f"{s}_acc": metrics.accuracy(model, loaders[key], device)
        for s, key in EVAL_LOADERS.items()
    }
    scores["mia"] = mia.mia_score(
        model, loaders["forget_eval"], loaders["test"], device
    )
    return scores


def run(cfg: RunConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"[run] {cfg.run_id} on {device}")

    loaders = data.get_loaders(cfg)
    original, _ = train.load_or_train("original", cfg, loaders, device)
    retrained, retrain_seconds = train.load_or_train("retrained", cfg, loaders, device)

    if cfg.method == "retrain":
        unlearned, seconds = retrained, retrain_seconds
    else:
        unlearn_fn = methods.get_method(cfg.method)
        with Timer() as t:
            unlearned = unlearn_fn(copy.deepcopy(original), loaders, cfg, device)
        seconds = t.seconds

    scores = evaluate(unlearned, loaders, device)
    target = evaluate(retrained, loaders, device)
    gap = {k: round(abs(scores[k] - target[k]), 4) for k in scores}

    result = {
        "run_id": cfg.run_id,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": str(device),
        "config": cfg.to_dict(),
        "scores": scores,
        "retrained_scores": target,
        "gap_to_retrain": gap,
        "seconds": round(seconds, 2),
        "retrain_seconds": round(retrain_seconds, 2),
        "time_ratio": round(seconds / retrain_seconds, 4) if retrain_seconds else None,
    }
    path = save_json(result, Path(cfg.results_dir) / f"{cfg.run_id}.json")
    print(f"[run] saved {path}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one unlearning experiment.")
    parser.add_argument(
        "--config", default="configs/default.yaml", help="YAML config file"
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override config values",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="only check and print the config"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(f"[dry-run] {cfg.run_id}")
        for key, value in cfg.to_dict().items():
            print(f"  {key}: {value}")
        return
    run(cfg)


if __name__ == "__main__":
    main()
