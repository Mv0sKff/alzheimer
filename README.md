# Alzheimer's classification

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
python main.py --backbone resnet18 --epochs 50
```

Results go to `sessions/<timestamp>/`. Resume with `--resume sessions/<timestamp>`.

Backbones:

- `resnet18/34/50`: 2D, one slice per item.
- `mil_resnet18/34/50`: 2.5D, one scan per item. A 2D ResNet encodes stacks of 3 neighbouring slices, and gated attention pools them into one prediction per scan.
- `medicalnet10/18/34/50`: 3D ResNet with MedicalNet weights, one scan per item.

The scan models read a uint8 volume cache (`cache/volumes.npy`, built on first use or with `python volumes.py <csv_dir>`), and augment and normalize the scans on the GPU.

Best recipe on the 5-fold validation: average several seeds of each of these two models, then both models equally, with `--all_scans`:

```sh
python main.py --backbone mil_resnet18 --head_lr_mult 10 --flip --seed <s>
python main.py --backbone medicalnet18 --volume_size 160 150 --head_lr_mult 10 --flip --seed <s>
```

## Evaluate

```sh
python evaluate.py sessions/<timestamp>
```

Writes `test_results.csv` and `test_predictions.csv` to the run directory. `--all_scans` averages all repeated scans of a subject, `--oof` writes out-of-fold validation predictions (`val_predictions.csv`) instead.

Ensemble of several runs (comma-separated runs are averaged first, then all groups equally):

```sh
python ensemble.py val sessions/a,sessions/b sessions/c --suffix _all
python ensemble.py test sessions/a,sessions/b sessions/c --suffix _all
```
