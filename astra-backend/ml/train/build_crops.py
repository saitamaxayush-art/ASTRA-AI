"""
Build Memmap uint16 Crop Caches for RIFE Fine-Tuning (Train / Val Only)
=======================================================================
File: ml/train/build_crops.py

For each day block in ml/splits/{train,val}.json, samples up to N (default 150)
384x384 cloud-active, 100%-valid, spike-free crop locations across all clean
scans of the block, and stores the raw uint16 values in a memmap under
ml/cache/<split>/ with an index.json. Never builds a cache for 'test'.
"""

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.data.dataset_v2 import list_scenes, load_scan_kelvin
from app.data.quality import count_spike_pixels, load_scan_quality


def _scan_is_clean(scan_rec: Dict[str, Any], q_scans: Dict[str, Any]) -> bool:
    npz_name = Path(scan_rec["npz_path"]).name
    for qv in q_scans.values():
        if Path(qv["npz_path"]).name == npz_name:
            return qv["status"] not in ("dropout", "bad_pixels")
    return True


def build_cache_for_split(
    split: str,
    n_crops: int = 150,
    crop_size: int = 384,
    stride: int = 128,
    variance_threshold: float = 150.0,
    spike_threshold_k: float = 20.0,
    seed: int = 42,
    max_blocks: int = 0,
    data_dir: str = "data/raw",
    splits_dir: str = "ml/splits",
    cache_root: str = "ml/cache",
) -> Dict[str, Any]:
    if split == "test":
        raise ValueError("Refusing to build training cache for 'test' split.")
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported split '{split}'. Must be 'train' or 'val'.")

    split_path = Path(splits_dir) / f"{split}.json"
    with open(split_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    q_path = Path("data/quality/scan_quality.json")
    q_scans = load_scan_quality(q_path).get("scans", {}) if q_path.exists() else {}
    all_scenes = {s["scene_id"]: s for s in list_scenes(data_dir)}

    out_dir = Path(cache_root) / split
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    scene_infos = split_data["scenes"]
    if max_blocks > 0:
        scene_infos = scene_infos[:max_blocks]

    blocks_index: List[Dict[str, Any]] = []
    total_locations = 0

    for b_idx, s_info in enumerate(scene_infos, start=1):
        sid = s_info["scene_id"]
        scene = all_scenes[sid]
        clean_scans = [sc for sc in scene["scans"] if _scan_is_clean(sc, q_scans)]
        if len(clean_scans) < 3:
            print(f"[{b_idx}/{len(scene_infos)}] Skipping {sid}: <3 clean scans")
            continue

        # Load uint16 + decoded Kelvin/mask for all clean scans in this block
        u16_list: List[np.ndarray] = []
        kelvin_list: List[np.ndarray] = []
        mask_list: List[np.ndarray] = []
        for sc in clean_scans:
            with np.load(sc["npz_path"]) as z:
                u16_list.append(z["cmi_uint16"])
            k_arr, v_mask, _ = load_scan_kelvin(sc["npz_path"], sc["json_path"])
            kelvin_list.append(k_arr)
            mask_list.append(v_mask)

        joint_valid = np.logical_and.reduce(mask_list)
        h, w = joint_valid.shape

        ys = np.arange(0, h - crop_size + 1, stride)
        xs = np.arange(0, w - crop_size + 1, stride)
        grid = [(int(y), int(x)) for y in ys for x in xs]
        perm = rng.permutation(len(grid))

        chosen_bboxes: List[List[int]] = []
        for idx in perm:
            y0, x0 = grid[int(idx)]
            y1, x1 = y0 + crop_size, x0 + crop_size
            if not np.all(joint_valid[y0:y1, x0:x1]):
                continue
            min_var = min(float(np.var(k[y0:y1, x0:x1])) for k in kelvin_list)
            if min_var < variance_threshold:
                continue
            has_spike = any(
                count_spike_pixels(k[y0:y1, x0:x1], threshold_k=spike_threshold_k) > 0
                for k in kelvin_list
            )
            if has_spike:
                continue
            chosen_bboxes.append([y0, x0, y1, x1])
            if len(chosen_bboxes) >= n_crops:
                break

        if not chosen_bboxes:
            print(f"[{b_idx}/{len(scene_infos)}] Warning: 0 valid cloud-active crops in {sid}")
            continue

        n_loc = len(chosen_bboxes)
        n_scans = len(clean_scans)
        memmap_name = f"{sid}.dat"
        memmap_path = out_dir / memmap_name
        mm = np.memmap(memmap_path, dtype=np.uint16, mode="w+", shape=(n_loc, n_scans, crop_size, crop_size))
        for li, (y0, x0, y1, x1) in enumerate(chosen_bboxes):
            for si, u16 in enumerate(u16_list):
                mm[li, si] = u16[y0:y1, x0:x1]
        mm.flush()
        del mm

        total_locations += n_loc
        blocks_index.append({
            "scene_id": sid,
            "memmap_file": memmap_name,
            "shape": [n_loc, n_scans, crop_size, crop_size],
            "dtype": "uint16",
            "locations": chosen_bboxes,
            "scans": [
                {
                    "scan_index": si,
                    "timestamp_start": sc["timestamp_start"],
                    "hour_id": sc["hour_id"],
                }
                for si, sc in enumerate(clean_scans)
            ],
        })
        print(
            f"[{b_idx}/{len(scene_infos)}] {sid}: cached {n_loc} locations x {n_scans} scans "
            f"({memmap_path.stat().st_size / (1024*1024):.1f} MB)"
        )

    index_payload = {
        "split": split,
        "crop_size": crop_size,
        "seed": seed,
        "variance_threshold_k2": variance_threshold,
        "spike_threshold_k": spike_threshold_k,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_blocks": len(blocks_index),
        "total_locations": total_locations,
        "blocks": blocks_index,
    }
    with open(out_dir / "index.json", "w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2)

    return index_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build uint16 memmap crop cache for train/val")
    parser.add_argument("--split", type=str, required=True, choices=["train", "val"])
    parser.add_argument("--n-crops", type=int, default=150)
    parser.add_argument("--crop-size", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-blocks", type=int, default=0, help="Limit blocks (0 = all)")
    parser.add_argument("--cache-root", type=str, default="ml/cache")
    args = parser.parse_args()

    res = build_cache_for_split(
        split=args.split,
        n_crops=args.n_crops,
        crop_size=args.crop_size,
        stride=args.stride,
        seed=args.seed,
        max_blocks=args.max_blocks,
        cache_root=args.cache_root,
    )
    print(f"Done: split={res['split']}, blocks={res['total_blocks']}, locations={res['total_locations']}")
