from monai.networks.nets import resnet as resnet3d
from torch import nn
from torchvision import models

from schemas import CLASSES

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
}
# 3D ResNets with MedicalNet weights (pretrained on 23 medical segmentation
# datasets), by depth. They take single-channel (N, 1, D, H, W) volumes.
MEDICALNET_DEPTHS = {
    "medicalnet10": 10,
    "medicalnet18": 18,
    "medicalnet34": 34,
    "medicalnet50": 50,
}
NUM_CLASSES = len(CLASSES)


def is_3d(backbone):
    return backbone in MEDICALNET_DEPTHS


def medicalnet(depth, pretrained):
    """MONAI 3D ResNet without a head. The weights are downloaded from Hugging Face."""
    bias_downsample, shortcut_type = resnet3d.get_medicalnet_pretrained_resnet_args(
        depth
    )
    return getattr(resnet3d, f"resnet{depth}")(
        pretrained=pretrained,
        spatial_dims=3,
        n_input_channels=1,
        feed_forward=False,
        # Stride 2 in all directions, like the stem the weights were trained with.
        conv1_t_stride=2,
        shortcut_type=shortcut_type,
        bias_downsample=bias_downsample,
    )


class MyModel(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True, num_classes=NUM_CLASSES):
        super().__init__()
        if is_3d(backbone):
            depth = MEDICALNET_DEPTHS[backbone]
            self.model = medicalnet(depth, pretrained)
            in_features = 512 if depth < 50 else 2048
        else:
            build, weights = BACKBONES[backbone]
            self.model = build(weights=weights if pretrained else None)
            in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
