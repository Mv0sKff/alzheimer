import argparse
import os
from pathlib import Path

from model import ALL_BACKBONES, is_3d


def get_args():
    parser = argparse.ArgumentParser(description="Parse model training options.")

    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        choices=ALL_BACKBONES,
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="sessions",
    )

    parser.add_argument("--resume", type=str, default=None)

    parser.add_argument(
        "--csv_dir", type=str, default=str(Path(__file__).resolve().parent / "data/csv")
    )

    # Length of the learning rate schedule (it cannot change when resuming)
    parser.add_argument("--epochs", type=int, default=30)

    # Default: 32 slices, or 8 volumes for the 3D and 2.5D backbones.
    parser.add_argument("--batch_size", type=int, default=None)

    # Learning rate of the pretrained backbone.
    parser.add_argument("--lr", type=float, default=1e-4)

    # The new head (and MIL attention) trains at lr * head_lr_mult.
    parser.add_argument("--head_lr_mult", type=float, default=1.0)

    parser.add_argument("--label_smoothing", type=float, default=0.0)

    # Decay of the weight moving average that is validated and saved (0: off).
    parser.add_argument("--ema", type=float, default=0.0)

    # Freeze the first N ResNet stages (1: stem, 2: stem and layer1, ...).
    parser.add_argument("--freeze_layers", type=int, default=0)

    # Dropout before the classifier of the 3D and 2.5D models.
    parser.add_argument("--dropout", type=float, default=0.3)

    # 2.5D: slice distance between the 3 channels, and slices sampled per training scan.
    parser.add_argument("--slice_gap", type=int, default=2)
    parser.add_argument("--train_slices", type=int, default=24)

    # In-plane (height, width) of the volumes. Default: the cached 248 x 232.
    parser.add_argument("--volume_size", type=int, nargs=2, default=None)

    # Random left-right flips of the volumes during training.
    parser.add_argument("--flip", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--weight_decay", type=float, default=1e-2)

    # Training slices drawn per subject in each epoch (see dataset.SubjectSampler).
    # For the 3D and 2.5D backbones it counts whole scans. Default: 32 slices or 4 scans.
    parser.add_argument("--slices_per_subject", type=int, default=None)

    # Linear learning rate warmup, followed by cosine decay to zero at --epochs.
    parser.add_argument("--warmup_epochs", type=int, default=1)

    # Epochs without a lower validation loss before stopping early.
    parser.add_argument("--patience", type=int, default=10)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--num_workers", type=int, default=min(6, os.cpu_count() or 1))

    # Random training augmentation (see dataset.TRAIN_AUGMENTATION).
    parser.add_argument(
        "--augment", action=argparse.BooleanOptionalAction, default=True
    )

    # Mixed precision, only used on CUDA.
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    volumes = is_3d(args.backbone)
    if args.batch_size is None:
        args.batch_size = 8 if volumes else 32
    if args.slices_per_subject is None:
        args.slices_per_subject = 4 if volumes else 32
    return args
