"""Check the runner's wiring with tiny fake parts (no data download, no training)."""

import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from unlearn import data, methods, metrics, mia, runner, train
from unlearn.config import RunConfig


def fake_loaders(cfg):
    ds = TensorDataset(torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,)))
    return {
        name: DataLoader(ds, batch_size=4)
        for name in ("train", "forget", "retain", "forget_eval", "retain_eval", "test")
    }


def fake_load_or_train(kind, cfg, loaders, device):
    return nn.Linear(4, 10), 10.0


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(data, "get_loaders", fake_loaders)
    monkeypatch.setattr(train, "load_or_train", fake_load_or_train)
    monkeypatch.setattr(metrics, "accuracy", lambda model, loader, device: 50.0)
    monkeypatch.setattr(mia, "mia_score", lambda model, f, t, device: 50.0)
    monkeypatch.setitem(
        methods.METHODS, "finetune", lambda model, loaders, cfg, device: model
    )


def test_run_saves_one_json(tmp_path, fakes):
    cfg = RunConfig(method="finetune", device="cpu", results_dir=str(tmp_path))
    result = runner.run(cfg)

    saved = json.loads((tmp_path / f"{cfg.run_id}.json").read_text())
    assert saved["run_id"] == cfg.run_id
    assert set(saved["scores"]) == {"forget_acc", "retain_acc", "test_acc", "mia"}
    assert saved["gap_to_retrain"]["forget_acc"] == 0
    assert result["retrain_seconds"] == 10.0


def test_retrain_method_uses_retrained_model(tmp_path, fakes):
    cfg = RunConfig(method="retrain", device="cpu", results_dir=str(tmp_path))
    assert runner.run(cfg)["time_ratio"] == 1.0


def test_missing_method_gives_clear_error(tmp_path, fakes):
    cfg = RunConfig(method="sisa", device="cpu", results_dir=str(tmp_path))
    with pytest.raises(NotImplementedError, match="sisa"):
        runner.run(cfg)


def test_dry_run_prints_config(capsys):
    runner.main(["--config", "configs/default.yaml", "--set", "seed=1", "--dry-run"])
    assert "resnet18_class_finetune_seed1" in capsys.readouterr().out
