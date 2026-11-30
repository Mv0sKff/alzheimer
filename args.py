import argparse
import os
from pathlib import Path


def get_args():
    parser = argparse.ArgumentParser(description="Parse model training options.")

    parser.add_argument("--output_dir", type=str, default="sessions")

    parser.add_argument("--resume", type=str, default=None)

    parser.add_argument(
        "--csv_dir", type=str, default=str(Path(__file__).resolve().parent / "data/csv")
    )

    # Length of the learning rate schedule (it cannot change when resuming)
    parser.add_argument("--epochs", type=int, default=30)

    # Scans per batch.
    parser.add_argument("--batch_size", type=int, default=8)

    # Learning rate of the pretrained encoder.
    parser.add_argument("--lr", type=float, default=1e-4)

    # The new attention pooling and classifier train at lr * head_lr_mult.
    parser.add_argument("--head_lr_mult", type=float, default=10.0)

    parser.add_argument("--weight_decay", type=float, default=1e-2)

    # Training scans drawn per subject in each epoch (see dataset.SubjectSampler).
    parser.add_argument("--scans_per_subject", type=int, default=4)

    # Linear learning rate warmup, followed by cosine decay to zero at --epochs.
    parser.add_argument("--warmup_epochs", type=int, default=1)

    # Epochs without a lower validation loss before stopping early.
    parser.add_argument("--patience", type=int, default=10)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--num_workers", type=int, default=min(6, os.cpu_count() or 1))

    # Random training augmentation (see dataset.augment).
    parser.add_argument(
        "--augment", action=argparse.BooleanOptionalAction, default=True
    )

    # Mixed precision, only used on CUDA.
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    return parser.parse_args()
