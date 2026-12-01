import pytest

from unlearn.config import RunConfig, load_config


def test_default_config_file_loads():
    cfg = load_config("configs/default.yaml")
    assert cfg.model == "resnet18"
    assert cfg.run_id == "resnet18_class_finetune_seed0"


def test_small_test_config_loads():
    cfg = load_config("configs/small_test.yaml")
    assert cfg.subset == 1000
    assert cfg.epochs == 1


def test_overrides_change_values_and_types():
    cfg = load_config(
        "configs/default.yaml", ["method=scrub", "seed=2", "method_args={epochs: 3}"]
    )
    assert cfg.method == "scrub"
    assert cfg.seed == 2
    assert cfg.method_args == {"epochs": 3}


@pytest.mark.parametrize(
    "bad", [["method=magic"], ["task=half"], ["colour=red"], ["seed"]]
)
def test_bad_values_are_rejected(bad):
    with pytest.raises(ValueError):
        load_config("configs/default.yaml", bad)


def test_config_without_file_uses_defaults():
    assert load_config() == RunConfig()
