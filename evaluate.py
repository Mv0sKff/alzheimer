import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from dataset import first_scan, make_dataset, worker_init
from model import MyModel, is_3d
from schemas import CLASSES, METRICS
from summary import fold_number, summary_table
from utils import metrics_from_probs, subject_probabilities
from volumes import ensure_cache

ROOT = Path(__file__).resolve().parent
PROB_COLUMNS = [f"P({c})" for c in CLASSES]


def predict(models, loader, use_amp=False, tta=False):
    """Return the softmax probabilities of every item in loader order, one array
    per model. Each batch is loaded once and passed through all models. With tta,
    the probabilities are averaged with those of the left-right flipped input."""
    device = next(models[0].parameters()).device
    probs = [[] for _ in models]
    with torch.inference_mode(), torch.autocast(device.type, enabled=use_amp):
        for i, batch in enumerate(loader, 1):
            images = loader.dataset.model_input(
                batch["image"].to(device, non_blocking=True)
            )
            if images.dim() == 4:
                images = images.contiguous(memory_format=torch.channels_last)
            for model, model_probs in zip(models, probs):
                p = torch.softmax(model(images).double(), dim=1)
                if tta:
                    p = (p + torch.softmax(model(images.flip(-1)).double(), dim=1)) / 2
                model_probs.append(p)
            print(f"\rbatch {i}/{len(loader)}", end="", flush=True)
    print()
    return [torch.cat(x).cpu().numpy() for x in probs]


def load_model(config, path, device):
    model = MyModel(
        backbone=config["backbone"],
        pretrained=False,
        slice_gap=config.get("slice_gap", 2),
        dropout=config.get("dropout", 0.3),
    )
    model.load_state_dict(torch.load(path, map_location=device))
    model = model.to(device)
    if not is_3d(config["backbone"]):
        model = model.to(memory_format=torch.channels_last)
    return model.eval()


def make_loader(config, df, batch_size, num_workers, device):
    volumes = is_3d(config["backbone"])
    if volumes:
        ensure_cache(ROOT / config["csv_dir"])
    dataset = make_dataset(df, volumes, size=config.get("volume_size"))
    return DataLoader(
        dataset,
        batch_size=batch_size or (8 if volumes else 64),
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init,
    )


def subject_table(subject_ids, subject_labels, subject_probs):
    table = pd.DataFrame(subject_probs, columns=PROB_COLUMNS)
    table.insert(0, "Subject", subject_ids)
    table.insert(1, "Class", [CLASSES[i] for i in subject_labels])
    table.insert(2, "Predicted", [CLASSES[i] for i in subject_probs.argmax(axis=1)])
    return table


def suffix(args):
    return ("_all" if args.all_scans else "") + ("_tta" if args.tta else "")


def out_of_fold(args, config, device, use_amp):
    """Every fold model predicts the first scan (or all scans) of each subject of its
    own validation fold. Writes val_predictions.csv with one row per subject."""
    csv_dir = ROOT / config["csv_dir"]
    tables = []
    for path in sorted(args.run_dir.glob("best_model_fold_*.pt"), key=fold_number):
        fold = fold_number(path)
        val_set = pd.read_csv(csv_dir / f"val_fold_{fold}.csv")
        if not args.all_scans:
            val_set = first_scan(val_set)
        loader = make_loader(config, val_set, args.batch_size, args.num_workers, device)
        model = load_model(config, path, device)
        (probs,) = predict([model], loader, use_amp, args.tta)
        dataset = loader.dataset
        table = subject_table(
            *subject_probabilities(dataset.labels, probs, dataset.subjects)
        )
        table.insert(0, "Fold", fold)
        tables.append(table)
    name = f"val_predictions{suffix(args)}.csv"
    pd.concat(tables).to_csv(args.run_dir / name, index=False, float_format="%.6f")
    print(f"Wrote {args.run_dir / name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/csv/test.csv")
    parser.add_argument("--all_scans", action="store_true")
    # Default: 64 slices, or 8 volumes for the 3D and 2.5D backbones.
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=min(8, os.cpu_count() or 1))
    # Also average over left-right flipped inputs.
    parser.add_argument("--tta", action="store_true")
    # Out-of-fold validation predictions instead of the test set.
    parser.add_argument("--oof", action="store_true")
    args = parser.parse_args()

    config = json.loads((args.run_dir / "args.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config["amp"] and device.type == "cuda"
    if args.oof:
        out_of_fold(args, config, device, use_amp)
        return

    model_paths = sorted(args.run_dir.glob("best_model_fold_*.pt"), key=fold_number)
    if not model_paths:
        raise SystemExit(f"No best_model_fold_*.pt files in {args.run_dir}")

    test_set = pd.read_csv(args.csv)
    # Like validation, only the first scan of each subject unless --all_scans.
    if not args.all_scans:
        test_set = first_scan(test_set)
    loader = make_loader(config, test_set, args.batch_size, args.num_workers, device)
    dataset = loader.dataset
    labels = dataset.labels
    subjects = dataset.subjects
    models = [load_model(config, path, device) for path in model_paths]
    print(
        f"{len(dataset)} {'volumes' if is_3d(config['backbone']) else 'slices'} of "
        f"{len(np.unique(subjects))} subjects, "
        f"{len(models)} models on {device}"
    )
    fold_probs = predict(models, loader, use_amp, args.tta)

    rows = {
        f"fold_{fold_number(path)}": dict(
            zip(METRICS, metrics_from_probs(labels, probs, subjects))
        )
        for path, probs in zip(model_paths, fold_probs)
    }
    # The ensemble averages the probabilities of all fold models.
    ensemble_probs = np.mean(fold_probs, axis=0)
    ensemble = dict(zip(METRICS, metrics_from_probs(labels, ensemble_probs, subjects)))
    results = pd.concat(
        [summary_table(rows), pd.DataFrame.from_dict({"ensemble": ensemble}, "index")]
    )
    results.to_csv(
        args.run_dir / f"test_results{suffix(args)}.csv", float_format="%.4f"
    )

    subject_ids, subject_labels, subject_probs = subject_probabilities(
        labels, ensemble_probs, subjects
    )
    subject_table(subject_ids, subject_labels, subject_probs).to_csv(
        args.run_dir / f"test_predictions{suffix(args)}.csv",
        index=False,
        float_format="%.6f",
    )

    matrix = confusion_matrix(
        subject_labels, subject_probs.argmax(axis=1), labels=range(len(CLASSES))
    )
    print(f"Test metrics ({args.csv.name}):")
    print(results.T.to_string(float_format="{:.4f}".format))
    print("Ensemble subject confusion matrix (rows: true, columns: predicted):")
    print(pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_string())


if __name__ == "__main__":
    main()
