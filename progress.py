"""Best-epoch validation metrics of every fold so far, for runs still in progress."""

import sys
from pathlib import Path

import pandas as pd

rows = []
for root in sys.argv[1:] or ["sessions"]:
    for path in sorted(Path(root).rglob("history_fold_*.csv")):
        history = pd.read_csv(path)
        best = history.loc[history["val_loss"].idxmin()]
        rows.append(
            {
                "run": path.parent.parent.name,
                "fold": path.stem.rsplit("_", 1)[1],
                "epochs": len(history),
                "best": int(best["epoch"]),
                "loss": best["val_loss"],
                "bacc": best["val_subject_balanced_accuracy"],
                "auc": best["val_subject_roc_auc"],
                "ap": best["val_subject_average_precision"],
            }
        )
table = pd.DataFrame(rows)
print(table.to_string(index=False, float_format="{:.3f}".format))
print(table.groupby("run")[["loss", "bacc", "auc", "ap"]].mean().round(3).to_string())
