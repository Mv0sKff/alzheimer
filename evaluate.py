"""Subject-level metrics of one run, or of the average of several runs (for example
the same settings with different seeds).

python evaluate.py RUN [RUN ...]        test set, averaging all fold models of all runs
python evaluate.py RUN [RUN ...] --oof  validation folds, each predicted by the fold
                                        models that did not train on it

The probabilities of all scans of a subject are averaged, unless --first_scan.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from dataset import first_scan, scan_dataset
from model import MyModel
from schemas import CLASSES
from summary import fold_number
from utils import classification_metrics, subject_probabilities
from volumes import ensure_cache

ROOT = Path(__file__).resolve().parent
PROB_COLUMNS = [f"P({c})" for c in CLASSES]
METRIC_NAMES = ["accuracy", "balanced_accuracy", "roc_auc", "average_precision"]


def load_model(path, device):
    state = torch.load(path, map_location=device)
    # Runs from before model.py was simplified saved the keys with a "model." prefix.
    state = {key.removeprefix("model."): value for key, value in state.items()}
    model = MyModel(pretrained=False)
    model.load_state_dict(state)
    return model.to(device).eval()


def predict(models, df, args, device):
    """One table per model with each subject's label and class probabilities, the
    mean over the subject's scans. Each batch is loaded once for all models."""
    dataset = scan_dataset(df)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    probs = [[] for _ in models]
    with (
        torch.inference_mode(),
        torch.autocast(device.type, enabled=device.type == "cuda"),
    ):
        for batch in loader:
            images = dataset.model_input(batch["image"].to(device, non_blocking=True))
            for model, model_probs in zip(models, probs):
                model_probs.append(torch.softmax(model(images).double(), dim=1).cpu())
    tables = []
    for model_probs in probs:
        subjects, labels, subject_probs = subject_probabilities(
            dataset.labels, torch.cat(model_probs).numpy(), dataset.subjects
        )
        table = pd.DataFrame(subject_probs, columns=PROB_COLUMNS)
        table.insert(0, "Subject", subjects)
        table.insert(1, "Label", labels)
        tables.append(table)
    return tables


def average(tables):
    """Mean probabilities of tables with the same subjects in the same order."""
    table = tables[0].copy()
    table[PROB_COLUMNS] = np.mean([t[PROB_COLUMNS].to_numpy() for t in tables], axis=0)
    return table


def metrics(table):
    labels = table["Label"].to_numpy()
    return dict(
        zip(
            METRIC_NAMES, classification_metrics(labels, table[PROB_COLUMNS].to_numpy())
        )
    )


def fold_metrics(table):
    """Mean and std over the folds, and the metrics of all folds pooled."""
    per_fold = pd.DataFrame([metrics(t) for _, t in table.groupby("Fold")])
    pooled = metrics(table)
    return {
        **{f"{k}_mean": per_fold[k].mean() for k in METRIC_NAMES},
        **{f"{k}_std": per_fold[k].std() for k in METRIC_NAMES},
        **{f"{k}_pooled": pooled[k] for k in METRIC_NAMES},
    }


def run_folds(run_dir):
    return sorted(fold_number(p) for p in run_dir.glob("best_model_fold_*.pt"))


def evaluate_test(args, device):
    ensure_cache(args.csv.parent)
    df = pd.read_csv(args.csv)
    if args.first_scan:
        df = first_scan(df)
    models = [
        load_model(run / f"best_model_fold_{fold}.pt", device)
        for run in args.runs
        for fold in run_folds(run)
    ]
    tables = iter(predict(models, df, args, device))
    # Each run is the average of its fold models, the ensemble the average of the runs.
    run_tables = [average([next(tables) for _ in run_folds(run)]) for run in args.runs]
    rows = {str(run): metrics(t) for run, t in zip(args.runs, run_tables)}
    ensemble = average(run_tables)
    if len(run_tables) > 1:
        rows["ensemble"] = metrics(ensemble)
    return pd.DataFrame.from_dict(rows, orient="index"), ensemble


def evaluate_oof(args, device):
    csv_dir = ROOT / json.loads((args.runs[0] / "args.json").read_text())["csv_dir"]
    ensure_cache(csv_dir)
    run_tables = [[] for _ in args.runs]
    ensemble_tables = []
    for fold in run_folds(args.runs[0]):
        df = pd.read_csv(csv_dir / f"val_fold_{fold}.csv")
        if args.first_scan:
            df = first_scan(df)
        models = [
            load_model(run / f"best_model_fold_{fold}.pt", device) for run in args.runs
        ]
        tables = predict(models, df, args, device)
        for table, run_table in zip(tables, run_tables):
            run_table.append(table.assign(Fold=fold))
        ensemble_tables.append(average(tables).assign(Fold=fold))
    rows = {str(r): fold_metrics(pd.concat(t)) for r, t in zip(args.runs, run_tables)}
    ensemble = pd.concat(ensemble_tables)
    if len(args.runs) > 1:
        rows["ensemble"] = fold_metrics(ensemble)
    return pd.DataFrame.from_dict(rows, orient="index"), ensemble


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--oof", action="store_true")
    parser.add_argument("--first_scan", action="store_true")
    parser.add_argument("--csv", type=Path, default=ROOT / "data/csv/test.csv")
    # Where the results go. Default: the run directory, if there is only one.
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    if args.out is None:
        if len(args.runs) > 1:
            raise SystemExit("--out is needed for several runs")
        args.out = args.runs[0]
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split = "val" if args.oof else "test"
    results, ensemble = (evaluate_oof if args.oof else evaluate_test)(args, device)
    results.to_csv(args.out / f"{split}_results.csv", float_format="%.4f")
    predictions = ensemble.assign(
        Class=[CLASSES[i] for i in ensemble["Label"]],
        Predicted=[CLASSES[i] for i in ensemble[PROB_COLUMNS].to_numpy().argmax(1)],
    ).drop(columns="Label")
    predictions.to_csv(
        args.out / f"{split}_predictions.csv", index=False, float_format="%.6f"
    )

    labels = ensemble["Label"].to_numpy()
    matrix = confusion_matrix(
        labels, ensemble[PROB_COLUMNS].to_numpy().argmax(1), labels=range(len(CLASSES))
    )
    print(f"Subject metrics ({split}):")
    print(results.T.to_string(float_format="{:.4f}".format))
    print("Subject confusion matrix (rows: true, columns: predicted):")
    print(pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_string())
    print(f"Wrote {split}_results.csv and {split}_predictions.csv to {args.out}")


if __name__ == "__main__":
    main()
