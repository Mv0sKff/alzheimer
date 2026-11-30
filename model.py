import torch
from monai.networks.nets import resnet as resnet3d
from torch import nn
from torchvision import models

from schemas import CLASSES

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
}
# 2.5D: a 2D backbone on stacks of neighbouring slices, attention pooling over the scan.
MIL_BACKBONES = {f"mil_{name}": name for name in BACKBONES}
# 3D ResNets with MedicalNet weights (pretrained on 23 medical segmentation
# datasets), by depth. They take single-channel (N, 1, D, H, W) volumes.
MEDICALNET_DEPTHS = {
    "medicalnet10": 10,
    "medicalnet18": 18,
    "medicalnet34": 34,
    "medicalnet50": 50,
}
ALL_BACKBONES = [*BACKBONES, *MIL_BACKBONES, *MEDICALNET_DEPTHS]
NUM_CLASSES = len(CLASSES)


def is_3d(backbone):
    """Whether the backbone takes whole scans instead of single slices."""
    return backbone in MEDICALNET_DEPTHS or backbone in MIL_BACKBONES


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


class SliceAttentionMIL(nn.Module):
    """2D backbone on 3-channel stacks of slices (s - gap, s, s + gap), followed by
    gated attention pooling (Ilse et al., 2018) over the slices of a scan."""

    def __init__(
        self,
        backbone,
        pretrained,
        num_classes,
        slice_gap,
        train_slices,
        num_slices=61,
        dropout=0.3,
    ):
        super().__init__()
        build, weights = BACKBONES[backbone]
        self.encoder = build(weights=weights if pretrained else None)
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.slice_gap = slice_gap
        self.train_slices = train_slices
        # Where a slice lies in the head matters, so add a learned position code.
        self.position = nn.Parameter(torch.zeros(num_slices, features))
        self.attention_v = nn.Linear(features, 128)
        self.attention_u = nn.Linear(features, 128)
        self.attention_w = nn.Linear(128, 1)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, num_classes))

    def forward(self, x):
        volume = x[:, 0]
        batch, depth = volume.shape[:2]
        gap = self.slice_gap
        centers = torch.arange(gap, depth - gap, device=x.device)
        if self.training and self.train_slices < len(centers):
            pick = torch.randperm(len(centers), device=x.device)[: self.train_slices]
            centers = centers[pick.sort().values]
        stacks = torch.stack(
            [volume[:, centers - gap], volume[:, centers], volume[:, centers + gap]],
            dim=2,
        )
        images = stacks.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        features = self.encoder(images).view(batch, len(centers), -1)
        features = features + self.position[centers]
        scores = self.attention_w(
            torch.tanh(self.attention_v(features))
            * torch.sigmoid(self.attention_u(features))
        )
        weights = torch.softmax(scores.float(), dim=1).to(features.dtype)
        return self.fc((weights * features).sum(dim=1))


class MyModel(nn.Module):
    def __init__(
        self,
        backbone="resnet18",
        pretrained=True,
        num_classes=NUM_CLASSES,
        slice_gap=2,
        train_slices=24,
        dropout=0.3,
        freeze_layers=0,
    ):
        super().__init__()
        if backbone in MIL_BACKBONES:
            self.model = SliceAttentionMIL(
                MIL_BACKBONES[backbone],
                pretrained,
                num_classes,
                slice_gap,
                train_slices,
                dropout=dropout,
            )
        elif backbone in MEDICALNET_DEPTHS:
            depth = MEDICALNET_DEPTHS[backbone]
            self.model = medicalnet(depth, pretrained)
            in_features = 512 if depth < 50 else 2048
            self.model.fc = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(in_features, num_classes)
            )
        else:
            build, weights = BACKBONES[backbone]
            self.model = build(weights=weights if pretrained else None)
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

        if freeze_layers:
            self.freeze(freeze_layers)

    def freeze(self, count):
        """Freeze the first count stages (stem, layer1, ...) of a ResNet backbone."""
        resnet = self.model.encoder if hasattr(self.model, "encoder") else self.model
        stages = [
            [resnet.conv1, resnet.bn1],
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        ]
        for stage in stages[:count]:
            for module in stage if isinstance(stage, list) else [stage]:
                module.requires_grad_(False)

    def parameter_groups(self):
        """Pretrained backbone parameters and the newly initialized head parameters."""
        head = [
            p
            for name, p in self.model.named_parameters()
            if name.startswith(("fc.", "position", "attention_"))
        ]
        head_ids = {id(p) for p in head}
        backbone = [
            p for p in self.parameters() if id(p) not in head_ids and p.requires_grad
        ]
        return backbone, head

    def forward(self, x):
        return self.model(x)
