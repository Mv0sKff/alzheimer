import torch
from torch import nn
from torchvision import models

from schemas import CLASSES

NUM_CLASSES = len(CLASSES)
SLICES_PER_SCAN = 61
# Distance in slices between the 3 channels of a stack.
SLICE_GAP = 2
# Stacks sampled per scan in training. Evaluation uses all of them.
TRAIN_STACKS = 24


class MyModel(nn.Module):
    """2.5D classifier of a whole scan. An ImageNet ResNet-18 encodes 3-channel stacks
    of slices (s - 2, s, s + 2), and gated attention pooling (Ilse et al., 2018) over
    the stacks gives one prediction per scan."""

    def __init__(self, pretrained=True, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = models.resnet18(weights=weights)
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        # Where a slice lies in the scan matters, so add a learned position code.
        self.position = nn.Parameter(torch.zeros(SLICES_PER_SCAN, features))
        self.attention_v = nn.Linear(features, 128)
        self.attention_u = nn.Linear(features, 128)
        self.attention_w = nn.Linear(128, 1)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, num_classes))

    def parameter_groups(self):
        """Pretrained encoder parameters and the newly initialized head parameters."""
        head = [p for n, p in self.named_parameters() if not n.startswith("encoder.")]
        return list(self.encoder.parameters()), head

    def forward(self, x):
        volume = x[:, 0]
        batch, depth = volume.shape[:2]
        centers = torch.arange(SLICE_GAP, depth - SLICE_GAP, device=x.device)
        if self.training and TRAIN_STACKS < len(centers):
            pick = torch.randperm(len(centers), device=x.device)[:TRAIN_STACKS]
            centers = centers[pick.sort().values]
        stacks = torch.stack(
            [
                volume[:, centers - SLICE_GAP],
                volume[:, centers],
                volume[:, centers + SLICE_GAP],
            ],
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
