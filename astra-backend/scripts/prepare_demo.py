"""
Precompute and Cache Real Demo Scenes (Offline Demo Readiness)
==============================================================
File: scripts/prepare_demo.py

Automatically selects 3 clean demo scenes across data/raw/manifest.json:
  - "calm": lowest Farneback motion
  - "fast": highest Farneback motion
  - "hard": largest Farneback error (MSE) vs ground truth
Precomputes all ready methods at t = [1/3, 2/3] on a valid 512x512 cloud-active
crop and writes data/demo_cache/demo_cache.json labeled "cached" and
"illustrative, not an evaluation".
"""

import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.data.dataset_v2 import crop_region, list_scenes, load_scan_kelvin
from app.data.quality import load_scan_quality
from app.processing.kelvin_metrics import compute_kelvin_metrics
from app.processing.methods import get_method_registry
from app.processing.optical_flow import compute_farneback_flow
from app.processing.reconstruction_service import reconstruct_region


def _find_best_cloud_crop(f0: np.ndarray, m0: np.ndarray, m1: np.ndarray, mg: np.ndarray) -> Tuple[int, int, int, int]:
    best_bbox = (2000, 2000, 2512, 2512)
    best_var = -1.0
    joint = m0 & m1 & mg
    for y in range(1000, 4000, 512):
        for x in range(1000, 4000, 512):
            if np.all(joint[y:y + 512, x:x + 512]):
                v = float(np.var(f0[y:y + 512, x:x + 512]))
                if v > best_var:
                    best_var = v
                    best_bbox = (y, x, y + 512, x + 512)
    return best_bbox


def _measure_motion_magnitude(c0: np.ndarray, c1: np.ndarray) -> float:
    lo = float(min(np.nanmin(c0), np.nanmin(c1)))
    hi = float(max(np.nanmax(c0), np.nanmax(c1)))
    span = max(hi - lo, 1e-6)
    u0 = np.clip(((c0 - lo) / span) * 255.0, 0, 255).astype(np.uint8)
    u1 = np.clip(((c1 - lo) / span) * 255.0, 0, 255).astype(np.uint8)
    flow = compute_farneback_flow(u0, u1)
    return float(np.mean(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)))


def _scene_has_flagged_scans(scene: Dict[str, Any], q_scans: Dict[str, Any]) -> bool:
    for s in scene["scans"][:4]:
        npz_name = Path(s["npz_path"]).name
        for qv in q_scans.values():
            if Path(qv["npz_path"]).name == npz_name and qv["status"] in ("dropout", "bad_pixels"):
                return True
    return False


def main() -> None:
    q_path = ROOT_DIR / "data" / "quality" / "scan_quality.json"
    q_scans = load_scan_quality(q_path).get("scans", {}) if q_path.exists() else {}

    scenes = [
        s for s in list_scenes("data/raw")
        if s.get("scan_count", 0) >= 4 and not _scene_has_flagged_scans(s, q_scans)
    ]
    if len(scenes) < 3:
        raise RuntimeError(f"Need at least 3 clean scenes with >=4 scans; found {len(scenes)}")

    reg = get_method_registry()
    fb = reg.get("farneback")

    # Sample evenly across available clean scenes (up to 12) to pick calm, fast, hard
    step = max(1, len(scenes) // 12)
    candidates: List[Dict[str, Any]] = []
    for s in scenes[::step][:12]:
        f0, m0, _ = load_scan_kelvin(s["scans"][0]["npz_path"])
        fg, mg, _ = load_scan_kelvin(s["scans"][1]["npz_path"])
        f1, m1, _ = load_scan_kelvin(s["scans"][3]["npz_path"])
        bbox = _find_best_cloud_crop(f0, m0, m1, mg)
        c0, _, _ = crop_region(f0, m0, bbox)
        cg, _, _ = crop_region(fg, mg, bbox)
        c1, _, _ = crop_region(f1, m1, bbox)
        motion = _measure_motion_magnitude(c0, c1)
        pred_fb = fb.reconstruct(c0, c1, 1.0 / 3.0)
        fb_mse = compute_kelvin_metrics(pred_fb, cg)["mse"] or 0.0
        candidates.append({
            "scene": s,
            "bbox": bbox,
            "mean_motion_px": motion,
            "farneback_mse_t13": fb_mse,
        })

    calm = min(candidates, key=lambda c: c["mean_motion_px"])
    rem1 = [c for c in candidates if c["scene"]["scene_id"] != calm["scene"]["scene_id"]]
    fast = max(rem1, key=lambda c: c["mean_motion_px"])
    rem2 = [c for c in rem1 if c["scene"]["scene_id"] != fast["scene"]["scene_id"]]
    hard = max(rem2, key=lambda c: c["farneback_mse_t13"])

    final_chosen = [("calm", calm), ("fast", fast), ("hard", hard)]
    ready_names = [m.name for m in reg.ready_methods()]
    t_values = [1.0 / 3.0, 2.0 / 3.0]

    entries: List[Dict[str, Any]] = []
    scene_summaries: List[Dict[str, Any]] = []

    for label, cand in final_chosen:
        sid = cand["scene"]["scene_id"]
        bbox = cand["bbox"]
        print(
            f"Preparing [{label}] scene={sid} bbox={bbox} "
            f"motion={cand['mean_motion_px']:.2f} px fb_mse={cand['farneback_mse_t13']:.2f}..."
        )
        resp = reconstruct_region(
            scene_id=sid,
            t0_scan=0,
            t1_scan=3,
            bbox=bbox,
            methods=ready_names,
            t_values=t_values,
            data_dir="data/raw",
            include_png=True,
        )
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for item in resp["results"]:
            item_copy = dict(item)
            item_copy["cached"] = True
            item_copy["cache_source"] = "disk_demo_cache"
            item_copy["time_computed"] = now_iso
            item_copy["scene_category"] = label
            item_copy["note"] = "illustrative, not an evaluation"
            entries.append({
                "scene_id": sid,
                "scene_category": label,
                "t0_scan": 0,
                "t1_scan": 3,
                "bbox": list(bbox),
                "method": item["method"],
                "model_version": item["model_version"],
                "t": item["t"],
                "time_computed": now_iso,
                "note": "illustrative, not an evaluation",
                "result": item_copy,
            })
        scene_summaries.append({
            "scene_category": label,
            "scene_id": sid,
            "t0_scan": 0,
            "t1_scan": 3,
            "bbox": list(bbox),
            "mean_motion_px": round(cand["mean_motion_px"], 3),
            "farneback_mse_t13": round(cand["farneback_mse_t13"], 3),
            "note": "illustrative, not an evaluation",
        })

    out_dir = ROOT_DIR / "data" / "demo_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "demo_cache.json"
    payload = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "note": "illustrative, not an evaluation",
        "methods": ready_names,
        "t_values": t_values,
        "scenes": scene_summaries,
        "entries_count": len(entries),
        "entries": entries,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Saved {len(entries)} cached demo entries to {out_path}")


if __name__ == "__main__":
    main()
