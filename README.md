# Alzheimer's classification

2.5D classifier of whole MRI scans: an ImageNet ResNet-18 encodes stacks of 3 neighbouring slices, and attention pooling over the stacks gives one prediction per scan.

## Install

```sh
pip install -r requirements.txt
```

## Download dataset

[OASIS Alzheimer's Detection Dataset](https://www.kaggle.com/datasets/ninadaithal/imagesoasis)

Expected layout: `data/<class>/*.jpg` (for example `data/Non Demented/`).

## Generate CSV

```sh
python make_csv.py
```

Writes subject-level splits to `data/csv/`: `test.csv`, `train_fold_<k>.csv`, `val_fold_<k>.csv`. The 2 Moderate Dementia subjects are added to every training fold as Mild Dementia, and are not in the test or validation splits.

## Train

```sh
python main.py --seed 42
```

Trains one model per fold. Results go to `sessions/<timestamp>/`. Resume with `--resume sessions/<timestamp>`.

The scans are read from a uint8 cache, `cache/volumes.npy` (about 5 GB), built on first use. Augmentation and normalization run on the GPU.

The best results came from averaging several seeds, for example 42, 1, 2, 3 and 4.

## Evaluate

```sh
python evaluate.py sessions/<a> sessions/<b> ... --out sessions/ensemble
```

Averages all fold models of the given runs on the test set and writes `test_results.csv` and `test_predictions.csv`. The probabilities of all scans of a subject are averaged (`--first_scan` uses only the first). With `--oof` it evaluates the validation folds instead, each with the fold models that did not train on it.
