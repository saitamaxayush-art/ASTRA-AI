"""
ASTRA Evaluation Harness (Milestone B5)
=======================================
File: ml/evaluate.py

Evaluates all ready reconstruction methods via `method.reconstruct(f0, f1, t)`
on date-split 512x512 native-resolution Kelvin crops across 20/30/60-min
intervals, bins results by Farneback motion magnitude, computes confidence-vs-error
Spearman correlation, records package versions & git commit, and saves
per-sample JSONs + summary figures in ml/results/.
"""

import argparse
import datetime
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.data.dataset_v2 import (
    compute_ground_truth_schedule,
    crop_region,
    list_scenes,
    load_scan_kelvin,
)
from app.data.quality import load_scan_quality, sample_crops
from app.processing.kelvin_metrics import (
    compute_flow_confidence_kelvin,
    compute_kelvin_metrics,
    compute_residual_and_spearman,
)
from app.processing.methods import get_method_registry
from app.processing.optical_flow import compute_farneback_flow

INTERVAL_SPECS = [
    ("20_min", 0, 2),
    ("30_min", 0, 3),
    ("60_min", 0, 6),
]

MOTION_BINS = ["low (<5 px)", "medium (5-12 px)", "high (>=12 px)"]


def _motion_bin(mag_px: float) -> str:
    if mag_px < 5.0:
        return "low (<5 px)"
    if mag_px < 12.0:
        return "medium (5-12 px)"
    return "high (>=12 px)"


def _get_provenance() -> Dict[str, Any]:
    pkgs = {}
    for pkg in ("numpy", "torch", "torchvision", "opencv-python", "scikit-image", "scipy", "matplotlib"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = None

    git_commit = None
    git_dirty = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True
        ).strip()
        git_dirty = len(status_out) > 0
    except Exception:
        pass

    return {
        "python": platform.python_version(),
        "packages": pkgs,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def _scan_is_clean(scan_rec: Dict[str, Any], q_scans: Dict[str, Any]) -> bool:
    npz_name = Path(scan_rec["npz_path"]).name
    for qv in q_scans.values():
        if Path(qv["npz_path"]).name == npz_name:
            return qv["status"] not in ("dropout", "bad_pixels")
    return True


def _measure_farneback_motion(c0: np.ndarray, c1: np.ndarray) -> Tuple[np.ndarray, float]:
    lo = float(min(np.nanmin(c0), np.nanmin(c1)))
    hi = float(max(np.nanmax(c0), np.nanmax(c1)))
    span = max(hi - lo, 1e-6)
    u0 = np.clip(((c0 - lo) / span) * 255.0, 0, 255).astype(np.uint8)
    u1 = np.clip(((c1 - lo) / span) * 255.0, 0, 255).astype(np.uint8)
    flow = compute_farneback_flow(u0, u1)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return flow, float(np.mean(mag))


def run_evaluation(
    split: str = "test",
    crops_per_scene: int = 2,
    crop_size: int = 512,
    seed: int = 42,
    data_dir: str = "data/raw",
    splits_dir: str = "ml/splits",
    results_dir: str = "ml/results",
    final: bool = False,
    intervals: Optional[List[str]] = None,
    methods: Optional[List[str]] = None,
    output_name: Optional[str] = None,
    strips_dir: Optional[str] = None,
) -> Dict[str, Any]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    active_intervals = [spec for spec in INTERVAL_SPECS if intervals is None or spec[0] in intervals]

    split_path = Path(splits_dir) / f"{split}.json"
    with open(split_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    q_path = Path("data/quality/scan_quality.json")
    q_scans = load_scan_quality(q_path).get("scans", {}) if q_path.exists() else {}

    all_scenes = {s["scene_id"]: s for s in list_scenes(data_dir)}
    reg = get_method_registry()
    if methods:
        ready_methods = [reg.get(m_id) for m_id in methods]
    else:
        ready_methods = reg.ready_methods()
    method_names = [m.name for m in ready_methods]

    # 1. Sample or load reproducible crops per scene
    crops_manifest_path = Path(splits_dir) / f"{split}_crops.json"
    scene_crops_map: Dict[str, List[Dict[str, Any]]] = {}
    for s_info in split_data["scenes"]:
        sid = s_info["scene_id"]
        scene = all_scenes[sid]
        scans = scene["scans"]
        # Use clean scans in [0..6] (covering 20, 30, 60 min intervals)
        max_idx = min(6, len(scans) - 1)
        clean_scan_ids = [
            f"{scans[i]['hour_id']}/scan_{int(i % 6):02d}"
            for i in range(max_idx + 1)
            if _scan_is_clean(scans[i], q_scans)
        ]
        if len(clean_scan_ids) < 3:
            continue
        sampled = sample_crops(
            clean_scan_ids,
            size=crop_size,
            n=crops_per_scene,
            seed=seed,
            data_dir=data_dir,
        )
        scene_crops_map[sid] = sampled

    with open(crops_manifest_path, "w", encoding="utf-8") as cf:
        json.dump(
            {
                "split": split,
                "seed": seed,
                "crop_size": crop_size,
                "crops_per_scene": crops_per_scene,
                "crops_by_scene": scene_crops_map,
            },
            cf,
            indent=2,
        )

    # 2. Evaluate all intervals & methods
    per_sample_records: List[Dict[str, Any]] = []
    scatter_samples: Dict[str, Tuple[List[float], List[float]]] = {
        m: ([], []) for m in method_names
    }
    rng = np.random.default_rng(seed)

    for sid, crop_list in scene_crops_map.items():
        scene = all_scenes[sid]
        scans = scene["scans"]

        # Preload needed scans 0..max_idx once per scene
        max_idx = min(6, len(scans) - 1)
        loaded_scans: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for i in range(max_idx + 1):
            if _scan_is_clean(scans[i], q_scans):
                k_arr, v_mask, _ = load_scan_kelvin(scans[i]["npz_path"], scans[i]["json_path"])
                loaded_scans[i] = (k_arr, v_mask)

        for crop_idx, crop_meta in enumerate(crop_list):
            bbox = tuple(crop_meta["bbox"])

            for interval_name, idx0, idx1 in active_intervals:
                if idx1 >= len(scans):
                    continue
                if any(i not in loaded_scans for i in range(idx0, idx1 + 1)):
                    continue

                f0_full, m0_full = loaded_scans[idx0]
                f1_full, m1_full = loaded_scans[idx1]
                c0, cm0, _ = crop_region(f0_full, m0_full, bbox)
                c1, cm1, _ = crop_region(f1_full, m1_full, bbox)

                fb_flow, motion_mag = _measure_farneback_motion(c0, c1)
                m_bin = _motion_bin(motion_mag)
                gt_sched = compute_ground_truth_schedule(scans, idx0, idx1)

                # Cache flow per flow method for confidence calculation
                flow_by_method: Dict[str, Optional[np.ndarray]] = {"linear": None, "farneback": fb_flow, "farneback_bi": fb_flow}
                raft_m = reg.get("raft")
                if hasattr(raft_m, "compute_flow_with_metadata"):
                    raft_flow, _ = raft_m.compute_flow_with_metadata(c0, c1)
                    flow_by_method["raft"] = raft_flow
                    flow_by_method["raft_bi"] = raft_flow

                for g in gt_sched:
                    g_idx = g["scene_scan_index"]
                    t_val = g["true_t"]
                    fg_full, mg_full = loaded_scans[g_idx]
                    cg, cmg, _ = crop_region(fg_full, mg_full, bbox)
                    eval_mask = cm0 & cm1 & cmg

                    for m in ready_methods:
                        pred = m.reconstruct(c0, c1, t_val)
                        metrics = compute_kelvin_metrics(pred, cg, valid_mask=eval_mask)
                        conf = compute_flow_confidence_kelvin(c0, c1, flow_by_method.get(m.name), t_val)
                        abs_err, _, spearman_r = compute_residual_and_spearman(
                            pred, cg, conf, valid_mask=eval_mask
                        )

                        # Subsample 300 pixels per sample for scatter plot
                        if abs_err is not None:
                            valid_pts = np.flatnonzero(eval_mask & (~np.isnan(conf)) & (~np.isnan(abs_err)))
                            if valid_pts.size > 0:
                                pick = rng.choice(valid_pts, size=min(300, valid_pts.size), replace=False)
                                scatter_samples[m.name][0].extend(conf.ravel()[pick].tolist())
                                scatter_samples[m.name][1].extend(abs_err.ravel()[pick].tolist())

                        per_sample_records.append({
                            "scene_id": sid,
                            "date": sid[:10],
                            "crop_index": crop_idx,
                            "bbox": list(bbox),
                            "interval": interval_name,
                            "t0_scan": idx0,
                            "t1_scan": idx1,
                            "gt_scan": g_idx,
                            "t": round(t_val, 6),
                            "motion_mag_px": round(motion_mag, 4),
                            "motion_bin": m_bin,
                            "method": m.name,
                            "model_version": m.model_version,
                            "mse": metrics["mse"],
                            "rmse": metrics["rmse"],
                            "mae": metrics["mae"],
                            "psnr_db": metrics["psnr_db"],
                            "ssim": metrics["ssim"],
                            "cold_pixel_rmse": metrics["cold_pixel_rmse"],
                            "sharpness_ratio": metrics["sharpness_ratio"],
                            "laplacian_var_ratio": metrics["laplacian_var_ratio"],
                            "spearman_confidence_error": spearman_r,
                        })

    def _agg_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0}
        agg: Dict[str, Any] = {"n": len(rows)}
        for metric_k in ("mse", "rmse", "mae", "psnr_db", "ssim", "cold_pixel_rmse", "sharpness_ratio", "laplacian_var_ratio", "spearman_confidence_error"):
            vals = [r[metric_k] for r in rows if r[metric_k] is not None]
            agg[metric_k] = {
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals)) if vals else None,
            }
        return agg

    # 3. Aggregate mean +- std per method per motion bin & per gap
    summary_table: Dict[str, Dict[str, Dict[str, Any]]] = {}
    summary_by_gap: Dict[str, Dict[str, Dict[str, Any]]] = {}
    gap_names = [spec[0] for spec in active_intervals]
    for m_name in method_names:
        summary_table[m_name] = {
            m_bin: _agg_rows([r for r in per_sample_records if r["method"] == m_name and r["motion_bin"] == m_bin])
            for m_bin in MOTION_BINS
        }
        summary_by_gap[m_name] = {
            g_name: _agg_rows([r for r in per_sample_records if r["method"] == m_name and r["interval"] == g_name])
            for g_name in gap_names
        }

    # 3b. Paired comparisons with 95% CI by bootstrap over DAYS
    paired_comparisons = _compute_paired_comparisons(per_sample_records, method_names, seed=seed)

    provenance = _get_provenance()
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_payload = {
        "split": split,
        "final": final,
        "seed": seed,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "units": "K",
        "data_range_kelvin": 170.0,
        "plus_minus_meaning": "Standard deviation (std) across evaluated samples; paired comparisons report 95% bootstrap CI over days.",
        "total_samples": len(per_sample_records),
        "provenance": provenance,
        "summary_by_method_and_gap": summary_by_gap,
        "summary_by_method_and_motion_bin": summary_table,
        "paired_comparisons": paired_comparisons,
        "samples": per_sample_records,
    }
    suffix = "_final" if final else ""
    eval_path = out_dir / (output_name if output_name else f"eval_{split}{suffix}.json")
    with open(eval_path, "w", encoding="utf-8") as ef:
        json.dump(eval_payload, ef, indent=2)

    if strips_dir:
        _save_val_strips(
            scene_crops_map=scene_crops_map,
            all_scenes=all_scenes,
            q_scans=q_scans,
            reg=reg,
            out_dir=Path(strips_dir),
            n_strips=6,
        )

    # 4. Generate figures
    _plot_error_vs_motion(summary_table, method_names, out_dir / f"error_vs_motion_bin{suffix}.png")
    _plot_confidence_scatter(scatter_samples, per_sample_records, method_names, out_dir / f"confidence_vs_error_scatter{suffix}.png")

    return eval_payload


def _plot_error_vs_motion(
    summary_table: Dict[str, Dict[str, Dict[str, Any]]],
    method_names: List[str],
    out_path: Path,
) -> None:
    x = np.arange(len(MOTION_BINS))
    width = 0.8 / max(1, len(method_names))
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, m_name in enumerate(method_names):
        means = []
        stds = []
        for b in MOTION_BINS:
            entry = summary_table[m_name][b]
            if entry.get("n", 0) > 0 and entry["rmse"]["mean"] is not None:
                means.append(entry["rmse"]["mean"])
                stds.append(entry["rmse"]["std"])
            else:
                means.append(0.0)
                stds.append(0.0)
        ax.bar(x + (i - (len(method_names) - 1) / 2) * width, means, width, yerr=stds, capsize=4, label=m_name)

    ax.set_xticks(x)
    ax.set_xticklabels(MOTION_BINS)
    ax.set_ylabel("RMSE (Kelvin)")
    ax.set_title("Reconstruction Error (RMSE) vs Motion Magnitude Bin")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confidence_scatter(
    scatter_samples: Dict[str, Tuple[List[float], List[float]]],
    per_sample_records: List[Dict[str, Any]],
    method_names: List[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(method_names), figsize=(5 * len(method_names), 4.5), sharey=True)
    if len(method_names) == 1:
        axes = [axes]

    for ax, m_name in zip(axes, method_names):
        confs, errs = scatter_samples[m_name]
        sp_vals = [
            r["spearman_confidence_error"]
            for r in per_sample_records
            if r["method"] == m_name and r["spearman_confidence_error"] is not None
        ]
        mean_sp = float(np.mean(sp_vals)) if sp_vals else 0.0
        ax.scatter(confs, errs, s=4, alpha=0.25)
        ax.set_xlabel("Heuristic Confidence [0, 1]")
        ax.set_title(f"{m_name} (mean Spearman r={mean_sp:.3f})")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Absolute Error (Kelvin)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _compute_paired_comparisons(
    per_sample_records: List[Dict[str, Any]],
    method_names: List[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    by_key: Dict[Tuple[str, int, str, int, str], float] = {}
    for r in per_sample_records:
        if r.get("rmse") is not None:
            by_key[(r["scene_id"], r["crop_index"], r["interval"], r["gt_scan"], r["method"])] = float(r["rmse"])

    classical_candidates = [m for m in ("farneback_bi", "farneback") if m in method_names]
    best_classical = None
    best_classical_rmse = float("inf")
    for cm in classical_candidates:
        vals = [r["rmse"] for r in per_sample_records if r["method"] == cm and r.get("rmse") is not None]
        if vals and float(np.mean(vals)) < best_classical_rmse:
            best_classical_rmse = float(np.mean(vals))
            best_classical = cm

    pairs: List[Tuple[str, str]] = [("rife_astra", "rife")]
    for cand in ("rife_astra_v2a", "rife_astra_v2b"):
        if cand in method_names and "rife_astra" in method_names:
            pairs.append((cand, "rife_astra"))
        if cand in method_names and best_classical:
            pairs.append((cand, best_classical))
    if best_classical:
        pairs.append(("rife_astra", best_classical))
    pairs.append(("rife", "linear"))

    rng = np.random.default_rng(seed)
    out: List[Dict[str, Any]] = []
    for m_a, m_b in pairs:
        if m_a not in method_names or m_b not in method_names:
            continue
        diffs_by_day: Dict[str, List[float]] = {}
        all_diffs: List[float] = []
        wins = 0
        for (sid, cidx, iv, gt_s, meth), rmse_a in by_key.items():
            if meth != m_a:
                continue
            rmse_b = by_key.get((sid, cidx, iv, gt_s, m_b))
            if rmse_b is None:
                continue
            diff = rmse_a - rmse_b
            all_diffs.append(diff)
            if rmse_a < rmse_b:
                wins += 1
            diffs_by_day.setdefault(sid[:10], []).append(diff)

        days = sorted(diffs_by_day.keys())
        if not all_diffs or not days:
            continue
        boot_means = []
        for _ in range(n_boot):
            sampled_days = rng.choice(days, size=len(days), replace=True)
            pooled = []
            for d in sampled_days:
                pooled.extend(diffs_by_day[d])
            boot_means.append(float(np.mean(pooled)))
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        out.append({
            "method_a": m_a,
            "method_b": m_b,
            "n_pairs": len(all_diffs),
            "n_days": len(days),
            "n_boot": n_boot,
            "mean_rmse_diff_k": float(np.mean(all_diffs)),
            "ci_95_low_k": float(ci_low),
            "ci_95_high_k": float(ci_high),
            "win_fraction": float(wins / len(all_diffs)),
        })
    return out


def _save_val_strips(
    scene_crops_map: Dict[str, List[Dict[str, Any]]],
    all_scenes: Dict[str, Any],
    q_scans: Dict[str, Any],
    reg: Any,
    out_dir: Path,
    n_strips: int = 6,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    strip_methods = [m for m in ("rife", "rife_astra", "rife_astra_v2a", "rife_astra_v2b") if m in [x["id"] for x in reg.list_methods()]]
    saved = 0
    for sid, crop_list in scene_crops_map.items():
        if saved >= n_strips:
            break
        scene = all_scenes[sid]
        scans = scene["scans"]
        if len(scans) <= 3 or any(not _scan_is_clean(scans[i], q_scans) for i in (0, 1, 3)):
            continue
        bbox = tuple(crop_list[0]["bbox"])
        f0_full, m0_full, _ = load_scan_kelvin(scans[0]["npz_path"], scans[0]["json_path"])
        f1_full, m1_full, _ = load_scan_kelvin(scans[3]["npz_path"], scans[3]["json_path"])
        fg_full, mg_full, _ = load_scan_kelvin(scans[1]["npz_path"], scans[1]["json_path"])
        c0, _, _ = crop_region(f0_full, m0_full, bbox)
        c1, _, _ = crop_region(f1_full, m1_full, bbox)
        cg, _, _ = crop_region(fg_full, mg_full, bbox)
        t_val = 1.0 / 3.0

        preds = {}
        for mn in strip_methods:
            try:
                preds[mn] = reg.get(mn).reconstruct(c0, c1, t_val)
            except Exception:
                pass

        panels = [("T0", c0), ("T1", c1), ("GT", cg)] + [(mn, preds[mn]) for mn in strip_methods if mn in preds]
        res_panels = [(f"|{mn}-GT|", np.abs(preds[mn] - cg)) for mn in ("rife_astra", "rife_astra_v2a", "rife_astra_v2b") if mn in preds]
        total_cols = len(panels) + len(res_panels)
        fig, axes = plt.subplots(1, total_cols, figsize=(3.2 * total_cols, 3.6))
        for idx, (title, arr) in enumerate(panels):
            axes[idx].imshow(arr, cmap="gray_r", vmin=170.0, vmax=340.0)
            axes[idx].set_title(title, fontsize=9)
            axes[idx].axis("off")
        for r_idx, (title, err) in enumerate(res_panels):
            im = axes[len(panels) + r_idx].imshow(err, cmap="turbo", vmin=0.0, vmax=15.0)
            axes[len(panels) + r_idx].set_title(f"{title} (0-15 K)", fontsize=9)
            axes[len(panels) + r_idx].axis("off")
            plt.colorbar(im, ax=axes[len(panels) + r_idx], fraction=0.046, pad=0.04)
        fig.suptitle(f"{sid} | 30_min t=0.333 | 512x512", fontsize=10)
        plt.tight_layout()
        plt.savefig(out_dir / f"strip_{saved+1:02d}_{sid}.png", dpi=140)
        plt.close(fig)
        saved += 1


def _print_group_table(title: str, group_dict: Dict[str, Dict[str, Dict[str, Any]]], buckets: List[str], bucket_label: str) -> None:
    print(f"\n=== {title} ===")
    print("Note: '+-' denotes standard deviation (std) across samples in each bucket.")
    header = f"{'Method':<15} {bucket_label:<18} {'N':>4} | {'RMSE (K)':>12} | {'Cold<235K':>12} | {'SSIM':>12} | {'SharpRatio':>12} | {'LapVarRatio':>12}"
    print(header)
    print("-" * len(header))
    for m_name, sub in group_dict.items():
        for b in buckets:
            d = sub.get(b, {})
            n = d.get("n", 0)
            if n == 0:
                continue
            def fmt(k, p=2):
                m_v, s_v = d[k]["mean"], d[k]["std"]
                if m_v is None:
                    return "null"
                return f"{m_v:.{p}f}+-{s_v:.{p}f}"
            print(
                f"{m_name:<15} {b:<18} {n:>4} | "
                f"{fmt('rmse', 2):>12} | {fmt('cold_pixel_rmse', 2):>12} | "
                f"{fmt('ssim', 3):>12} | {fmt('sharpness_ratio', 3):>12} | {fmt('laplacian_var_ratio', 3):>12}"
            )


def print_summary_table(eval_payload: Dict[str, Any]) -> None:
    print(f"\n=== Evaluation (split={eval_payload['split']}, samples={eval_payload['total_samples']}, units=K, range=170 K) ===")
    gaps = list(next(iter(eval_payload["summary_by_method_and_gap"].values())).keys())
    _print_group_table("Per-Gap Summary", eval_payload["summary_by_method_and_gap"], gaps, "Gap")
    _print_group_table("Per-Motion-Bin Summary", eval_payload["summary_by_method_and_motion_bin"], MOTION_BINS, "Motion Bin")

    paired = eval_payload.get("paired_comparisons", [])
    if paired:
        print("\n=== Paired RMSE Comparisons (95% CI by 1000-sample Bootstrap over DAYS) ===")
        print("Note: Delta = RMSE(A) - RMSE(B) in Kelvin (negative = A better); Win Frac = fraction of samples where RMSE(A) < RMSE(B).")
        p_hdr = f"{'Comparison (A vs B)':<28} {'Pairs':>6} {'Days':>5} | {'Mean Delta (K)':>14} | {'95% CI (K)':>18} | {'Win Frac':>9}"
        print(p_hdr)
        print("-" * len(p_hdr))
        for p in paired:
            lbl = f"{p['method_a']} vs {p['method_b']}"
            ci = f"[{p['ci_95_low_k']:+.3f}, {p['ci_95_high_k']:+.3f}]"
            print(f"{lbl:<28} {p['n_pairs']:>6} {p['n_days']:>5} | {p['mean_rmse_diff_k']:>+14.3f} | {ci:>18} | {p['win_fraction']:>9.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ASTRA B5 Evaluation Harness")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--crops-per-scene", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rife-checkpoint", type=str, default=None, help="Optional fine-tuned RIFE checkpoint path")
    parser.add_argument("--intervals", type=str, default="20_min,30_min,60_min", help="Comma-separated intervals (20_min,30_min,60_min)")
    parser.add_argument("--methods", type=str, default=None, help="Optional comma-separated method IDs")
    parser.add_argument("--output-name", type=str, default=None, help="Optional output JSON filename inside results_dir")
    parser.add_argument("--strips-dir", type=str, default=None, help="Optional output directory for 6 VAL comparison strips")
    parser.add_argument("--final", action="store_true", help="Mark as final held-out evaluation and save *_final artifacts")
    args = parser.parse_args()

    if args.rife_checkpoint:
        from app.processing.methods import RifeMethod

        reg = get_method_registry()
        reg.register(RifeMethod(checkpoint_path=Path(args.rife_checkpoint)))

    iv_list = [s.strip() for s in args.intervals.split(",") if s.strip()]
    m_list = [s.strip() for s in args.methods.split(",") if s.strip()] if args.methods else None
    payload = run_evaluation(
        split=args.split,
        crops_per_scene=args.crops_per_scene,
        seed=args.seed,
        final=args.final,
        intervals=iv_list,
        methods=m_list,
        output_name=args.output_name,
        strips_dir=args.strips_dir,
    )
    print_summary_table(payload)
