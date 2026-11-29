"""ResNet-18 changed for small 32x32 images."""

from torch import nn
from torchvision.models import resnet18 as tv_resnet18


def resnet18(num_classes: int = 10) -> nn.Module:
    """torchvision ResNet-18 with a 3x3 first conv and no max-pool.

    The ImageNet version shrinks a 32x32 image too fast (7x7 stride-2 conv + max-pool),
    which costs a lot of accuracy on CIFAR-10. This is the usual CIFAR fix.
    """
    model = tv_resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
