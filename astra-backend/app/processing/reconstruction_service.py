"""
Pure, Job-Ready Region & Reconstruction Service (Kelvin float32)
==================================================================
File: app/processing/reconstruction_service.py

No FastAPI/HTTP request objects. Provides:
- `get_region_data(...)` for POST /region
- `reconstruct_region(...)` for POST /reconstruct
"""

import base64
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.data.dataset_v2 import (
    compute_ground_truth_schedule,
    crop_region,
    kelvin_to_display_png_bytes,
    list_scenes,
    load_scan_kelvin,
)
from app.processing.kelvin_metrics import (
    COLD_PIXEL_THRESHOLD_K,
    KELVIN_DATA_SPAN,
    KELVIN_RANGE_MAX,
    KELVIN_RANGE_MIN,
    array_to_colormap_png_bytes,
    compute_flow_confidence_kelvin,
    compute_kelvin_metrics,
    compute_residual_and_spearman,
)
from app.processing.methods import get_method_registry
from app.processing.optical_flow import warp_frame_forward

# Cache keyed by (scene_id, t0_scan, t1_scan, bbox_tuple, method, round(t, 6), model_version)
_RECONSTRUCT_V2_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_DEMO_CACHE_PATH = "data/demo_cache/demo_cache.json"
_DEMO_CACHE_LOADED = False


def _load_demo_cache_into_memory() -> None:
    """Load precomputed demo cache from disk into _RECONSTRUCT_V2_CACHE if available."""
    global _DEMO_CACHE_LOADED
    if _DEMO_CACHE_LOADED:
        return
    _DEMO_CACHE_LOADED = True
    import json as _json
    from pathlib import Path

    p = Path(_DEMO_CACHE_PATH)
    if not p.exists():
        return
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = _json.load(f)
        for item in data.get("entries", []):
            key = (
                item["scene_id"],
                int(item["t0_scan"]),
                int(item["t1_scan"]),
                tuple(item["bbox"]),
                item["method"],
                round(float(item["t"]), 6),
                item["model_version"],
            )
            res = dict(item["result"])
            res["cached"] = True
            res["cache_source"] = "disk_demo_cache"
            _RECONSTRUCT_V2_CACHE[key] = res
    except Exception:
        pass


class SceneNotFoundError(KeyError):
    """Raised when a requested scene_id is not present in data/raw/manifest.json."""


def _png_bytes_to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _load_scene_and_crops(
    scene_id: str,
    t0_scan: int,
    t1_scan: int,
    bbox: Tuple[int, int, int, int],
    data_dir: str = "data/raw",
) -> Dict[str, Any]:
    scenes = list_scenes(data_dir)
    matching = [s for s in scenes if s["scene_id"] == scene_id]
    if not matching:
        raise SceneNotFoundError(f"Scene '{scene_id}' not found in {data_dir}/manifest.json")
    scene = matching[0]
    scans = scene["scans"]
    gt_schedule = compute_ground_truth_schedule(scans, t0_scan, t1_scan)

    # Enforce scan_quality.json check for T0, T1, and any GT scans in between
    from pathlib import Path
    from app.data.quality import load_scan_quality

    q_path = Path("data/quality/scan_quality.json")
    if q_path.exists():
        q_report = load_scan_quality(q_path)
        q_scans = q_report.get("scans", {})
        for idx in [t0_scan, t1_scan] + [g["scene_scan_index"] for g in gt_schedule]:
            s_rec = scans[idx]
            scan_id = f"{s_rec['hour_id']}/scan_{int(idx % 6):02d}"
            # Also match by npz_path relative to data_dir
            q_match = q_scans.get(scan_id)
            if q_match is None:
                npz_name = Path(s_rec["npz_path"]).name
                for qv in q_scans.values():
                    if Path(qv["npz_path"]).name == npz_name:
                        q_match = qv
                        break
            if q_match and q_match["status"] in ("dropout", "bad_pixels"):
                raise ValueError(
                    f"Scan '{q_match['scan_id']}' is flagged '{q_match['status']}' "
                    f"(valid_fraction={q_match['valid_fraction']:.4f}, bad_fraction={q_match['bad_fraction']:.6f}) "
                    "and cannot be used."
                )

    f0_full, m0_full, meta0 = load_scan_kelvin(scans[t0_scan]["npz_path"], scans[t0_scan]["json_path"])
    f1_full, m1_full, meta1 = load_scan_kelvin(scans[t1_scan]["npz_path"], scans[t1_scan]["json_path"])

    c0, cm0, valid_bbox = crop_region(f0_full, m0_full, bbox)
    c1, cm1, _ = crop_region(f1_full, m1_full, valid_bbox)

    if not np.all(cm0):
        invalid_cnt = int(cm0.size - np.count_nonzero(cm0))
        raise ValueError(f"Requested bbox {valid_bbox} contains {invalid_cnt} invalid pixel(s) in T0 scan {t0_scan}.")
    if not np.all(cm1):
        invalid_cnt = int(cm1.size - np.count_nonzero(cm1))
        raise ValueError(f"Requested bbox {valid_bbox} contains {invalid_cnt} invalid pixel(s) in T1 scan {t1_scan}.")

    gt_crops: List[Dict[str, Any]] = []
    for g in gt_schedule:
        fg, mg, _ = load_scan_kelvin(g["npz_path"], g["json_path"])
        cg, cmg, _ = crop_region(fg, mg, valid_bbox)
        if not np.all(cmg):
            invalid_cnt = int(cmg.size - np.count_nonzero(cmg))
            raise ValueError(
                f"Requested bbox {valid_bbox} contains {invalid_cnt} invalid pixel(s) in GT scan {g['scene_scan_index']}."
            )
        gt_crops.append({
            "scene_scan_index": g["scene_scan_index"],
            "timestamp_start": g["timestamp_start"],
            "true_t": g["true_t"],
            "kelvin": cg,
            "valid_mask": cmg,
        })

    return {
        "scene": scene,
        "bbox": valid_bbox,
        "region_size": [int(c0.shape[0]), int(c0.shape[1])],
        "t0": {
            "scene_scan_index": t0_scan,
            "timestamp_start": scans[t0_scan]["timestamp_start"],
            "kelvin": c0,
            "valid_mask": cm0,
            "metadata": meta0,
        },
        "t1": {
            "scene_scan_index": t1_scan,
            "timestamp_start": scans[t1_scan]["timestamp_start"],
            "kelvin": c1,
            "valid_mask": cm1,
            "metadata": meta1,
        },
        "ground_truths": gt_crops,
    }


def get_region_data(
    scene_id: str,
    t0_scan: int,
    t1_scan: int,
    bbox: Tuple[int, int, int, int],
    data_dir: str = "data/raw",
    include_png: bool = True,
) -> Dict[str, Any]:
    """Pure function backing POST /region."""
    loaded = _load_scene_and_crops(scene_id, t0_scan, t1_scan, bbox, data_dir=data_dir)
    c0 = loaded["t0"]["kelvin"]
    c1 = loaded["t1"]["kelvin"]

    def _frame_payload(arr: np.ndarray, mask: np.ndarray, ts: str, idx: int, extra: Dict[str, Any]) -> Dict[str, Any]:
        valid_vals = arr[mask]
        payload: Dict[str, Any] = {
            "kind": "observed",
            "scene_scan_index": idx,
            "timestamp_start": ts,
            "min_kelvin": float(np.min(valid_vals)) if valid_vals.size else None,
            "max_kelvin": float(np.max(valid_vals)) if valid_vals.size else None,
            "valid_pixels": int(np.count_nonzero(mask)),
            **extra,
        }
        if include_png:
            payload["image"] = _png_bytes_to_data_url(
                kelvin_to_display_png_bytes(arr, mask, KELVIN_RANGE_MIN, KELVIN_RANGE_MAX, inverted=True)
            )
            payload["display_mapping"] = {
                "min_k": KELVIN_RANGE_MIN,
                "max_k": KELVIN_RANGE_MAX,
                "inverted": True,
                "note": "cold=bright display only",
            }
        return payload

    return {
        "scene_id": scene_id,
        "bbox": list(loaded["bbox"]),
        "bbox_size": loaded["region_size"],
        "region_size": loaded["region_size"],
        "n_pixels": int(c0.size),
        "units": "K",
        "data_range_kelvin": KELVIN_DATA_SPAN,
        "t0": _frame_payload(c0, loaded["t0"]["valid_mask"], loaded["t0"]["timestamp_start"], t0_scan, {"t": 0.0}),
        "t1": _frame_payload(c1, loaded["t1"]["valid_mask"], loaded["t1"]["timestamp_start"], t1_scan, {"t": 1.0}),
        "ground_truths": [
            _frame_payload(
                g["kelvin"],
                g["valid_mask"],
                g["timestamp_start"],
                g["scene_scan_index"],
                {"true_t": g["true_t"]},
            )
            for g in loaded["ground_truths"]
        ],
    }


def reconstruct_region(
    scene_id: str,
    t0_scan: int,
    t1_scan: int,
    bbox: Tuple[int, int, int, int],
    methods: List[str],
    t_values: List[float],
    data_dir: str = "data/raw",
    include_png: bool = True,
    gt_tolerance: float = 1e-3,
) -> Dict[str, Any]:
    """Pure function backing POST /reconstruct."""
    _load_demo_cache_into_memory()
    if not methods:
        raise ValueError("methods list must not be empty")
    if not t_values:
        raise ValueError("t_values list must not be empty")
    for t in t_values:
        if not (0.0 <= float(t) <= 1.0):
            raise ValueError(f"t={t} out of range [0.0, 1.0]")

    registry = get_method_registry()
    resolved_methods = []
    for name in methods:
        m = registry.get(name)
        if m.status != "ready":
            raise ValueError(
                f"Method '{m.name}' has status='{m.status}' and cannot run on Kelvin data: {m.notes}"
            )
        resolved_methods.append(m)

    loaded = _load_scene_and_crops(scene_id, t0_scan, t1_scan, bbox, data_dir=data_dir)
    c0 = loaded["t0"]["kelvin"]
    c1 = loaded["t1"]["kelvin"]
    cm0 = loaded["t0"]["valid_mask"]
    cm1 = loaded["t1"]["valid_mask"]
    valid_bbox = loaded["bbox"]
    gt_list = loaded["ground_truths"]

    # Precompute flow once per flow-based method for this region
    flow_cache: Dict[str, Tuple[Optional[np.ndarray], Dict[str, Any]]] = {}

    results: List[Dict[str, Any]] = []
    for m in resolved_methods:
        for t_raw in t_values:
            t_val = float(t_raw)
            cache_key = (
                scene_id,
                int(t0_scan),
                int(t1_scan),
                tuple(valid_bbox),
                m.name,
                round(t_val, 6),
                m.model_version,
            )
            if cache_key in _RECONSTRUCT_V2_CACHE:
                results.append(_RECONSTRUCT_V2_CACHE[cache_key])
                continue

            # Compute frame + flow (for heuristic confidence)
            if hasattr(m, "compute_flow_with_metadata"):
                if m.name not in flow_cache:
                    flow_cache[m.name] = m.compute_flow_with_metadata(c0, c1)
                flow, method_meta = flow_cache[m.name]
                k_min = float(np.nanmin([np.nanmin(c0), np.nanmin(c1)]))
                f0_filled = np.where(np.isnan(c0), np.float32(k_min), c0).astype(np.float32)
                pred = warp_frame_forward(f0_filled, flow, t=t_val).astype(np.float32)
                invalid = (~cm0) & (~cm1)
                if np.any(invalid):
                    pred[invalid] = np.nan
            else:
                flow = None
                pred, method_meta = m.reconstruct_with_metadata(c0, c1, t_val)

            # Match ground truth scan by true_t
            matched_gt = None
            best_dt = float("inf")
            for g in gt_list:
                dt = abs(t_val - g["true_t"])
                if dt <= gt_tolerance and dt < best_dt:
                    best_dt = dt
                    matched_gt = g

            gt_arr = matched_gt["kelvin"] if matched_gt is not None else None
            gt_mask = matched_gt["valid_mask"] if matched_gt is not None else None
            eval_mask = (cm0 & cm1 & gt_mask) if gt_mask is not None else (cm0 & cm1)

            if gt_arr is not None:
                metrics = compute_kelvin_metrics(pred, gt_arr, valid_mask=eval_mask)
            else:
                metrics = {
                    "mse": None,
                    "rmse": None,
                    "mae": None,
                    "psnr_db": None,
                    "ssim": None,
                    "cold_pixel_rmse": None,
                    "cold_pixels_count": 0,
                    "cold_pixel_threshold_k": COLD_PIXEL_THRESHOLD_K,
                    "n_pixels": int(np.count_nonzero(eval_mask)),
                    "units": "K",
                    "data_range_kelvin": KELVIN_DATA_SPAN,
                    "reason": f"No observed ground-truth scan within tolerance {gt_tolerance} of t={t_val:.6f}.",
                }

            conf = compute_flow_confidence_kelvin(c0, c1, flow, t_val)
            abs_err, residual_scale, spearman_r = compute_residual_and_spearman(
                pred, gt_arr, conf, valid_mask=eval_mask
            )

            valid_pred = pred[~np.isnan(pred)]
            valid_conf = conf[~np.isnan(conf)]

            entry: Dict[str, Any] = {
                "kind": "reconstructed",
                "method": m.name,
                "model_version": m.model_version,
                "t": t_val,
                "cached": False,
                "min_kelvin": float(np.min(valid_pred)) if valid_pred.size else None,
                "max_kelvin": float(np.max(valid_pred)) if valid_pred.size else None,
                "method_metadata": method_meta,
                "ground_truth_matched": (
                    {
                        "kind": "observed",
                        "scene_scan_index": matched_gt["scene_scan_index"],
                        "timestamp_start": matched_gt["timestamp_start"],
                        "true_t": matched_gt["true_t"],
                    }
                    if matched_gt is not None
                    else None
                ),
                "metrics": metrics,
                "confidence": {
                    "label": "heuristic",
                    "method": "forward_backward_flow_consistency",
                    "mean": float(np.mean(valid_conf)) if valid_conf.size else None,
                    "min": float(np.min(valid_conf)) if valid_conf.size else None,
                    "max": float(np.max(valid_conf)) if valid_conf.size else None,
                },
                "residual": residual_scale,
                "spearman_confidence_error": spearman_r,
            }

            if include_png:
                entry["image"] = _png_bytes_to_data_url(
                    kelvin_to_display_png_bytes(pred, ~np.isnan(pred), KELVIN_RANGE_MIN, KELVIN_RANGE_MAX, inverted=True)
                )
                entry["display_mapping"] = {
                    "min_k": KELVIN_RANGE_MIN,
                    "max_k": KELVIN_RANGE_MAX,
                    "inverted": True,
                    "note": "cold=bright display only",
                }
                entry["confidence"]["image"] = _png_bytes_to_data_url(
                    array_to_colormap_png_bytes(conf, 0.0, 1.0, cv2.COLORMAP_VIRIDIS)
                )
                entry["confidence"]["display_mapping"] = {"min": 0.0, "max": 1.0, "colormap": "viridis"}
                if abs_err is not None and residual_scale is not None:
                    max_err = max(residual_scale["max_error_k"], 1e-3)
                    entry["residual"]["image"] = _png_bytes_to_data_url(
                        array_to_colormap_png_bytes(abs_err, 0.0, max_err, cv2.COLORMAP_TURBO)
                    )
                    entry["residual"]["display_mapping"] = {
                        "min_k": 0.0,
                        "max_k": max_err,
                        "colormap": "turbo",
                    }

            cached_copy = dict(entry)
            cached_copy["cached"] = True
            _RECONSTRUCT_V2_CACHE[cache_key] = cached_copy
            results.append(entry)

    return {
        "scene_id": scene_id,
        "t0_scan": t0_scan,
        "t1_scan": t1_scan,
        "bbox": list(valid_bbox),
        "bbox_size": loaded["region_size"],
        "region_size": loaded["region_size"],
        "n_pixels": int(c0.size),
        "units": "K",
        "data_range_kelvin": KELVIN_DATA_SPAN,
        "results": results,
    }


def export_reconstruction(
    scene_id: str,
    t0_scan: int,
    t1_scan: int,
    bbox: Tuple[int, int, int, int],
    method: str,
    t_values: List[float],
    export_format: str = "json",
    data_dir: str = "data/raw",
) -> Tuple[bytes, str, str]:
    """
    Pure export function backing POST /export for 'gif', 'png', and 'json'.
    Returns (content_bytes, media_type, filename).
    """
    import io
    import json as _json
    from PIL import Image

    fmt = export_format.lower().strip()
    if fmt not in ("gif", "png", "json"):
        raise ValueError(f"Unsupported export format '{export_format}'. Must be 'gif', 'png', or 'json'.")

    if fmt == "json":
        payload = reconstruct_region(
            scene_id=scene_id,
            t0_scan=t0_scan,
            t1_scan=t1_scan,
            bbox=bbox,
            methods=[method],
            t_values=t_values,
            data_dir=data_dir,
            include_png=False,
        )
        return (
            _json.dumps(payload, indent=2).encode("utf-8"),
            "application/json",
            f"astra_{scene_id}_{method}.json",
        )

    # Validate method & load crops for image/gif export
    registry = get_method_registry()
    m = registry.get(method)
    if m.status != "ready":
        raise ValueError(f"Method '{m.name}' has status='{m.status}' and cannot run on Kelvin data: {m.notes}")
    if not t_values:
        raise ValueError("t_values list must not be empty")
    for t in t_values:
        if not (0.0 <= float(t) <= 1.0):
            raise ValueError(f"t={t} out of range [0.0, 1.0]")

    loaded = _load_scene_and_crops(scene_id, t0_scan, t1_scan, bbox, data_dir=data_dir)
    c0 = loaded["t0"]["kelvin"]
    c1 = loaded["t1"]["kelvin"]

    if fmt == "png":
        pred, _ = m.reconstruct_with_metadata(c0, c1, float(t_values[0]))
        png_bytes = kelvin_to_display_png_bytes(pred, ~np.isnan(pred), KELVIN_RANGE_MIN, KELVIN_RANGE_MAX)
        return png_bytes, "image/png", f"astra_{scene_id}_{method}_t{t_values[0]:.2f}.png"

    # fmt == "gif": T0 -> reconstructed frames -> T1
    frames_kelvin = [c0] + [m.reconstruct(c0, c1, float(t)) for t in sorted(t_values)] + [c1]
    pil_frames: List[Image.Image] = []
    for arr in frames_kelvin:
        png_b = kelvin_to_display_png_bytes(arr, ~np.isnan(arr), KELVIN_RANGE_MIN, KELVIN_RANGE_MAX)
        pil_frames.append(Image.open(io.BytesIO(png_b)).convert("P"))

    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=450,
        loop=0,
    )
    return buf.getvalue(), "image/gif", f"astra_{scene_id}_{method}.gif"
