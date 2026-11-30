"""Cache of every scan as one uint8 (slices, height, width) volume in a .npy file."""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
VOLUMES_PATH = CACHE_DIR / "volumes.npy"
INDEX_PATH = CACHE_DIR / "volumes_index.csv"
# The head ends before x = 464 in every scan, the rest is background.
CROP_WIDTH = 464
# The source slices draw 1 mm (front to back, width) and 1.25 mm (left to right,
# height) voxels the same size, so they are stretched 1.25x in width. Halving the
# width overcorrects: the heads are about 0.62x their true front-to-back length.
# Width 464 // 1.25 would keep the true proportions
SLICE_SIZE = (248, CROP_WIDTH // 2)
SLICES_PER_SCAN = 61


def scan_ids(df):
    """Scan id (subject, session and mpr number) of every row, e.g. OAS1_0002_MR1_mpr-1."""
    return df["Path"].str.extract(r"(OAS1_\d+_MR\d+_mpr-\d+)_", expand=False)


def read_scan(paths):
    height, width = SLICE_SIZE
    slices = []
    for path in paths:
        img = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {ROOT / path}")
        slices.append(
            cv2.resize(
                img[:, :CROP_WIDTH], (width, height), interpolation=cv2.INTER_AREA
            )
        )
    return np.stack(slices)


def build_cache(csv_dir, workers=32):
    images = pd.concat(
        [pd.read_csv(path) for path in sorted(Path(csv_dir).glob("*.csv"))]
    ).drop_duplicates("Path")
    images["ScanId"] = scan_ids(images)
    images = images.sort_values(["ScanId", "Slice"])
    scans = [paths.to_numpy() for _, paths in images.groupby("ScanId")["Path"]]
    if any(len(paths) != SLICES_PER_SCAN for paths in scans):
        raise ValueError(f"Every scan needs {SLICES_PER_SCAN} slices")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = VOLUMES_PATH.with_suffix(f".{os.getpid()}.tmp.npy")
    volumes = np.lib.format.open_memmap(
        tmp_path,
        mode="w+",
        dtype=np.uint8,
        shape=(len(scans), SLICES_PER_SCAN, *SLICE_SIZE),
    )
    with Pool(workers) as pool:
        for i, volume in enumerate(pool.imap(read_scan, scans, chunksize=4)):
            volumes[i] = volume
    volumes.flush()
    del volumes
    index = pd.DataFrame({"ScanId": sorted(images["ScanId"].unique())})
    index.to_csv(INDEX_PATH.with_suffix(".tmp"), index=False)
    INDEX_PATH.with_suffix(".tmp").replace(INDEX_PATH)
    tmp_path.replace(VOLUMES_PATH)
    print(f"Cached {len(scans)} scans to {VOLUMES_PATH}")


def ensure_cache(csv_dir):
    if not (VOLUMES_PATH.exists() and INDEX_PATH.exists()):
        build_cache(csv_dir)


def cache_rows():
    """Row of every scan id in the cached volumes."""
    index = pd.read_csv(INDEX_PATH)["ScanId"]
    return pd.Series(np.arange(len(index)), index=index)


if __name__ == "__main__":
    build_cache(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/csv")
