import torch
from torchvision.models import resnet18


def test_resnet18_forward():
    model = resnet18(num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    assert out.shape == (2, 10)
