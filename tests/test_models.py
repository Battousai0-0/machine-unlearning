import pytest
import torch

from unlearn.config import MODELS
from unlearn.models import get_model


@pytest.mark.parametrize("name", MODELS)
def test_every_config_model_gives_10_scores_per_image(name):
    model = get_model(name).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_resnet18_keeps_resolution_at_start():
    model = get_model("resnet18")
    assert model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, torch.nn.Identity)


def count(model):
    return sum(p.numel() for p in model.parameters())


def test_model_sizes_are_reasonable():
    assert 10e6 < count(get_model("resnet18")) < 12e6
    assert count(get_model("vit_small")) < 5e6


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        get_model("alexnet")
