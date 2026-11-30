from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from volumes import VOLUMES_PATH, cache_rows, scan_ids

ROOT = Path(__file__).resolve().parent
# Statistics used to pretrain the torchvision IMAGENET1K_V1 ResNet weights.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Mild geometric and intensity changes for training. No flips, so the left and
# right hemispheres keep their sides. Empty areas are filled with black background.
TRAIN_AUGMENTATION = v2.Compose(
    [
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        # TODO add more
    ]
)

# Intensities (in 0..1) above this count as head, the rest as background.
FOREGROUND_THRESHOLD = 0.05

# DataLoader is already parallel so only 1 OpenCV thread
cv2.setNumThreads(0)


def worker_init(_):
    """The DataLoader workers already run in parallel, so 1 torch thread each."""
    torch.set_num_threads(1)


def first_scan(df):
    """Keep only the slices of each subject's first scan (session and mpr number)."""
    scan = df["Path"].str.extract(r"_(MR\d+_mpr-\d+)_", expand=False)
    return df[scan == scan.groupby(df["Subject"]).transform("first")]


class SubjectSampler(Sampler):
    """Each epoch, draws slices_per_subject random items (slices or volumes) of every
    subject from all its scans, in random order, so every subject counts equally."""

    def __init__(self, subjects, slices_per_subject, generator):
        _, subject_ids = np.unique(subjects, return_inverse=True)
        self.groups = [
            torch.from_numpy(np.flatnonzero(subject_ids == i))
            for i in range(subject_ids.max() + 1)
        ]
        self.slices_per_subject = slices_per_subject
        self.generator = generator

    def __len__(self):
        return len(self.groups) * self.slices_per_subject

    def __iter__(self):
        k = self.slices_per_subject
        picks = [
            group[torch.randperm(len(group), generator=self.generator)[:k]]
            if len(group) >= k
            else group[torch.randint(len(group), (k,), generator=self.generator)]
            for group in self.groups
        ]
        indices = torch.cat(picks)
        order = torch.randperm(len(indices), generator=self.generator)
        yield from indices[order].tolist()


def read_img(file_path):
    img = cv2.imread(str(ROOT / file_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {ROOT / file_path}")
    return img


class alzheimers_dataset(Dataset):
    def __init__(self, dataset, augment=False):
        self.dataset = dataset
        self.augment = augment
        self.paths = dataset["Path"].to_numpy()
        self.subjects = dataset["Subject"].to_numpy()
        self.labels = dataset["Label"].to_numpy()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img = read_img(self.paths[idx])

        img = torch.from_numpy(img).float().div(255).unsqueeze(0)
        if self.augment:
            img = TRAIN_AUGMENTATION(img)

        # Grayscale to a 3-channel tensor normalized like the ImageNet inputs.
        img = (img.expand(3, -1, -1) - IMAGENET_MEAN) / IMAGENET_STD

        return {"image": img, "subject": self.subjects[idx], "target": self.labels[idx]}

    def model_input(self, images):
        return images


def uniform(n, low, high, device):
    return torch.empty(n, device=device).uniform_(low, high)


def augment_volumes(x, flip):
    """Training augmentation of a (B, D, H, W) batch in 0..1, on its device. Every
    scan gets its own random change, the same for all of its slices."""
    batch, depth = x.shape[:2]
    device = x.device
    # Shift by up to 2 slices, repeating the edge slices.
    shift = torch.randint(-2, 3, (batch, 1), device=device)
    index = (torch.arange(depth, device=device) - shift).clamp(0, depth - 1)
    x = x.gather(1, index[:, :, None, None].expand_as(x))
    # In-plane rotation up to 10 degrees, scaling 0.9 to 1.1, translation up to 5%.
    angle = uniform(batch, -10, 10, device).deg2rad()
    scale = uniform(batch, 0.9, 1.1, device)
    cos, sin = angle.cos() / scale, angle.sin() / scale
    theta = torch.stack(
        [
            torch.stack([cos, -sin, uniform(batch, -0.1, 0.1, device)], 1),
            torch.stack([sin, cos, uniform(batch, -0.1, 0.1, device)], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    # Brightness, gamma and contrast.
    brightness, contrast = (
        uniform(batch, 0.8, 1.2, device).view(-1, 1, 1, 1) for _ in range(2)
    )
    gamma = uniform(batch, 0.8, 1.25, device).view(-1, 1, 1, 1)
    x = (x * brightness).clamp(0, 1) ** gamma
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean).clamp(0, 1)
    if flip:
        flipped = torch.rand(batch, device=device) < 0.5
        x = torch.where(flipped.view(-1, 1, 1, 1), x.flip(-1), x)
    return x


def normalize_volumes(x):
    """Z-score every scan with its foreground statistics, like the MedicalNet
    pretraining."""
    foreground = (x > FOREGROUND_THRESHOLD).to(x.dtype)
    count = foreground.sum(dim=(1, 2, 3), keepdim=True).clamp(min=2)
    mean = (x * foreground).sum(dim=(1, 2, 3), keepdim=True) / count
    var = (((x - mean) * foreground) ** 2).sum(dim=(1, 2, 3), keepdim=True) / (
        count - 1
    )
    return (x - mean) / var.sqrt()


class volume_dataset(Dataset):
    """One item is a whole scan: its slices stacked to a uint8 (1, D, H, W) volume,
    read from the cache built by volumes.py. Resizing, augmentation and
    normalization run batched on the GPU in model_input."""

    def __init__(self, dataset, augment=False, size=None, flip=False):
        scans = dataset.groupby(scan_ids(dataset), sort=True)
        # One row per scan.
        self.dataset = scans[["Subject", "Label"]].first()
        self.rows = cache_rows()[self.dataset.index].to_numpy()
        self.dataset = self.dataset.reset_index(drop=True)
        self.augment = augment
        self.size = size
        self.flip = flip
        self.subjects = self.dataset["Subject"].to_numpy()
        self.labels = self.dataset["Label"].to_numpy()
        # Opened in each worker, since a memmap would be copied when pickled.
        self.volumes = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        if self.volumes is None:
            self.volumes = np.load(VOLUMES_PATH, mmap_mode="r")
        volume = torch.from_numpy(np.array(self.volumes[self.rows[idx]]))
        return {
            "image": volume.unsqueeze(0),
            "subject": self.subjects[idx],
            "target": self.labels[idx],
        }

    def model_input(self, images):
        x = images[:, 0].float().div(255)
        if self.size is not None:
            x = F.interpolate(x, size=list(self.size), mode="bilinear", antialias=True)
        if self.augment:
            x = augment_volumes(x, self.flip)
        return normalize_volumes(x).unsqueeze(1)


def make_dataset(dataset, volumes, augment=False, size=None, flip=False):
    if volumes:
        return volume_dataset(dataset, augment, size, flip)
    return alzheimers_dataset(dataset, augment)
