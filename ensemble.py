"""Subject-level metrics of runs and of the average of their probabilities.

python ensemble.py val group [group ...]   out-of-fold validation (evaluate.py --oof)
python ensemble.py test group [group ...]  test set (evaluate.py)

A group is one run dir or several comma-separated run dirs (for example the seeds
of one model). The runs of a group are averaged first, then all groups equally.

For val, "folds" is the mean and std over the 5 validation folds and "pooled" uses
all out-of-fold subjects together. --suffix selects the prediction files of
evaluate.py --all_scans and --tta, e.g. --suffix _all_tta.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from schemas import CLASSES
from utils import classification_metrics

PROB_COLUMNS = [f"P({c})" for c in CLASSES]
NAMES = ["acc", "bacc", "auc", "ap"]


def metrics(table):
    labels = table["Class"].map(CLASSES.index).to_numpy()
    return dict(
        zip(NAMES, classification_metrics(labels, table[PROB_COLUMNS].to_numpy()))
    )


def average(tables):
    """Average the probabilities of the same subjects over several runs."""
    keys = [c for c in ("Fold", "Subject", "Class") if c in tables[0]]
    stacked = pd.concat(tables)
    return stacked.groupby(keys, as_index=False)[PROB_COLUMNS].mean()


def describe(table, split):
    if split == "test":
        return {k: f"{v:.3f}" for k, v in metrics(table).items()}
    per_fold = pd.DataFrame([metrics(t) for _, t in table.groupby("Fold")])
    pooled = metrics(table)
    return {
        **{f"{k}": f"{per_fold[k].mean():.3f}±{per_fold[k].std():.3f}" for k in NAMES},
        **{f"pooled_{k}": f"{pooled[k]:.3f}" for k in NAMES},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    stem = "val_predictions" if args.split == "val" else "test_predictions"
    name = f"{stem}{args.suffix}.csv"
    rows = {}
    tables = []
    for group in args.groups:
        runs = [pd.read_csv(Path(run_dir) / name) for run_dir in group.split(",")]
        for run_dir, run in zip(group.split(","), runs):
            rows[run_dir] = describe(run, args.split)
        tables.append(average(runs))
        if len(runs) > 1:
            rows[f"group {len(tables)}"] = describe(tables[-1], args.split)
    ensemble = average(tables)
    if len(tables) > 1:
        rows["ensemble"] = describe(ensemble, args.split)
    print(pd.DataFrame.from_dict(rows, orient="index").to_string())

    labels = ensemble["Class"].map(CLASSES.index).to_numpy()
    predictions = ensemble[PROB_COLUMNS].to_numpy().argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(CLASSES)))
    print("Subject confusion matrix (rows: true, columns: predicted):")
    print(pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_string())


if __name__ == "__main__":
    main()
