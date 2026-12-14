"""
Build Date-Based Train / Val / Test Splits (70 / 15 / 15)
==========================================================
File: ml/build_splits.py

Splits distinct dates from data/raw/manifest.json into ml/splits/{train,val,test}.json
with fixed seed, ensuring zero date leakage across splits.
"""

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.data.dataset_v2 import list_scenes, read_manifest_v2


def build_date_splits(
    data_dir: str = "data/raw",
    out_dir: str = "ml/splits",
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Dict[str, Any]:
    manifest = read_manifest_v2(Path(data_dir) / "manifest.json")
    scenes = list_scenes(data_dir)

    all_dates = sorted({h["date"] for h in manifest.get("hours", [])})
    n_days = len(all_dates)
    if n_days < 3:
        raise RuntimeError(f"Need at least 3 distinct days, found {n_days}")

    rng = np.random.default_rng(seed)
    perm_dates = list(np.array(all_dates)[rng.permutation(n_days)])

    n_train = int(round(n_days * train_frac))
    n_val = int(round(n_days * val_frac))
    n_test = n_days - n_train - n_val
    if n_test < 1:
        n_test = 1
        n_train -= 1

    split_dates = {
        "train": sorted(perm_dates[:n_train]),
        "val": sorted(perm_dates[n_train:n_train + n_val]),
        "test": sorted(perm_dates[n_train + n_val:]),
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split_name, dates in split_dates.items():
        date_set = set(dates)
        split_scenes = [
            s for s in scenes
            if s["scans"][0]["timestamp_start"][:10] in date_set
        ]
        payload = {
            "split": split_name,
            "seed": seed,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "n_days": len(dates),
            "n_scenes": len(split_scenes),
            "dates": dates,
            "scenes": [
                {
                    "scene_id": s["scene_id"],
                    "hours": s["hours"],
                    "scan_count": s["scan_count"],
                }
                for s in split_scenes
            ],
        }
        with open(out_path / f"{split_name}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        summary[split_name] = {"n_days": len(dates), "n_scenes": len(split_scenes), "dates": dates}

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build date-based 70/15/15 splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = build_date_splits(seed=args.seed)
    print(json.dumps(res, indent=2))
