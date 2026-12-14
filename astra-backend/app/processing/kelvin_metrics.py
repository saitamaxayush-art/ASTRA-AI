"""
Kelvin-Native Metrics, Heuristic Confidence, Residual & Spearman Correlation
==========================================================================
File: app/processing/kelvin_metrics.py

Computes MSE, MAE, PSNR (data_range 180-320 K = 140 K), and SSIM in float32
Kelvin while ignoring invalid pixels via mask. Also computes forward-backward
flow consistency confidence (labeled 'heuristic'), absolute-error residual in
Kelvin, and Spearman correlation between confidence and error.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim

KELVIN_RANGE_MIN = 170.0
KELVIN_RANGE_MAX = 340.0
KELVIN_DATA_SPAN = 170.0  # 170 K data range
COLD_PIXEL_THRESHOLD_K = 235.0


def compute_kelvin_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute MSE (K^2), RMSE (K), MAE (K), PSNR (data_range=170 K), SSIM (data_range=170 K),
    and cold-pixel RMSE (GT < 235 K) in Kelvin over valid pixels.
    """
    mask = (~np.isnan(pred)) & (~np.isnan(gt))
    if valid_mask is not None:
        mask = mask & valid_mask

    valid_count = int(np.count_nonzero(mask))
    if valid_count == 0:
        return {
            "mse": None,
            "rmse": None,
            "mae": None,
            "psnr_db": None,
            "ssim": None,
            "cold_pixel_rmse": None,
            "cold_pixels_count": 0,
            "cold_pixel_threshold_k": COLD_PIXEL_THRESHOLD_K,
            "sharpness_ratio": None,
            "laplacian_var_ratio": None,
            "n_pixels": 0,
            "units": "K",
            "data_range_kelvin": KELVIN_DATA_SPAN,
            "reason": "No valid overlapping pixels between prediction and ground truth.",
        }

    p_vals = pred[mask].astype(np.float64)
    g_vals = gt[mask].astype(np.float64)
    diff = p_vals - g_vals

    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    psnr_db = float(10.0 * np.log10((KELVIN_DATA_SPAN ** 2) / mse)) if mse > 0.0 else None

    # Cold-pixel RMSE where ground truth < 235 K
    cold_mask = g_vals < COLD_PIXEL_THRESHOLD_K
    cold_count = int(np.count_nonzero(cold_mask))
    cold_rmse = float(np.sqrt(np.mean(diff[cold_mask] ** 2))) if cold_count > 0 else None

    # SSIM with data_range=170.0 K
    p_img = np.where(mask, np.clip(pred, KELVIN_RANGE_MIN, KELVIN_RANGE_MAX), KELVIN_RANGE_MIN).astype(np.float32)
    g_img = np.where(mask, np.clip(gt, KELVIN_RANGE_MIN, KELVIN_RANGE_MAX), KELVIN_RANGE_MIN).astype(np.float32)
    _, ssim_map = skimage_ssim(p_img, g_img, data_range=KELVIN_DATA_SPAN, full=True)
    ssim_val = float(np.mean(ssim_map[mask]))

    # Sharpness ratio: mean gradient magnitude of pred / mean gradient magnitude of gt (1.0 = same sharpness)
    gy_p, gx_p = np.gradient(p_img.astype(np.float64))
    gy_g, gx_g = np.gradient(g_img.astype(np.float64))
    grad_p = float(np.mean(np.hypot(gx_p, gy_p)[mask]))
    grad_g = float(np.mean(np.hypot(gx_g, gy_g)[mask]))
    sharpness_ratio = float(grad_p / grad_g) if grad_g > 1e-8 else None

    # Laplacian-variance ratio: var(Laplacian(pred)) / var(Laplacian(gt)) (not used in any loss)
    lap_p = cv2.Laplacian(p_img.astype(np.float64), cv2.CV_64F)
    lap_g = cv2.Laplacian(g_img.astype(np.float64), cv2.CV_64F)
    var_lap_p = float(np.var(lap_p[mask]))
    var_lap_g = float(np.var(lap_g[mask]))
    laplacian_var_ratio = float(var_lap_p / var_lap_g) if var_lap_g > 1e-12 else None

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "psnr_db": psnr_db,
        "ssim": ssim_val,
        "cold_pixel_rmse": cold_rmse,
        "cold_pixels_count": cold_count,
        "cold_pixel_threshold_k": COLD_PIXEL_THRESHOLD_K,
        "sharpness_ratio": sharpness_ratio,
        "laplacian_var_ratio": laplacian_var_ratio,
        "n_pixels": valid_count,
        "units": "K",
        "data_range_kelvin": KELVIN_DATA_SPAN,
    }


def compute_flow_confidence_kelvin(
    f0: np.ndarray,
    f1: np.ndarray,
    flow: Optional[np.ndarray],
    t: float,
    sensitivity_k: float = 10.0,
) -> np.ndarray:
    """
    Forward-backward flow consistency heuristic in Kelvin:
        conf = exp(-|warped_0(t) - warped_1(1-t)| / sensitivity_k) in [0, 1]
    If flow is None (e.g. linear baseline), uses |f0 - f1|.
    """
    h, w = f0.shape[:2]
    f0_clean = np.where(np.isnan(f0), KELVIN_RANGE_MIN, f0).astype(np.float32)
    f1_clean = np.where(np.isnan(f1), KELVIN_RANGE_MIN, f1).astype(np.float32)

    if flow is None:
        consistency_err = np.abs(f0_clean - f1_clean)
    else:
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x0 = (grid_x - float(t) * flow[..., 0]).astype(np.float32)
        map_y0 = (grid_y - float(t) * flow[..., 1]).astype(np.float32)
        w0 = cv2.remap(f0_clean, map_x0, map_y0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        map_x1 = (grid_x + (1.0 - float(t)) * flow[..., 0]).astype(np.float32)
        map_y1 = (grid_y + (1.0 - float(t)) * flow[..., 1]).astype(np.float32)
        w1 = cv2.remap(f1_clean, map_x1, map_y1, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        consistency_err = np.abs(w0 - w1)

    conf = np.exp(-consistency_err / float(sensitivity_k)).astype(np.float32)
    invalid = np.isnan(f0) & np.isnan(f1)
    if np.any(invalid):
        conf[invalid] = np.nan
    return conf


def _spearman_corr_np(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Compute Spearman rank correlation between 1D arrays x and y."""
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    try:
        from scipy.stats import spearmanr

        res = spearmanr(x, y)
        val = float(res.statistic if hasattr(res, "statistic") else res[0])
        return None if np.isnan(val) else val
    except ImportError:
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        rx -= rx.mean()
        ry -= ry.mean()
        denom = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
        if denom == 0:
            return None
        return float(np.sum(rx * ry) / denom)


def compute_residual_and_spearman(
    pred: np.ndarray,
    gt: Optional[np.ndarray],
    confidence: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]], Optional[float]]:
    """
    Compute absolute-error residual (Kelvin) and Spearman correlation between
    confidence and absolute error over valid pixels.
    """
    if gt is None:
        return None, None, None

    mask = (~np.isnan(pred)) & (~np.isnan(gt)) & (~np.isnan(confidence))
    if valid_mask is not None:
        mask = mask & valid_mask

    abs_err = np.full(pred.shape[:2], np.nan, dtype=np.float32)
    abs_err[mask] = np.abs(pred[mask] - gt[mask]).astype(np.float32)

    if not np.any(mask):
        return abs_err, None, None

    err_vals = abs_err[mask]
    conf_vals = confidence[mask]
    scale_info = {
        "units": "K",
        "min_error_k": float(np.min(err_vals)),
        "max_error_k": float(np.max(err_vals)),
        "mean_error_k": float(np.mean(err_vals)),
    }
    spearman_r = _spearman_corr_np(conf_vals, err_vals)
    return abs_err, scale_info, spearman_r


def array_to_colormap_png_bytes(
    arr: np.ndarray,
    vmin: float,
    vmax: float,
    colormap: int = cv2.COLORMAP_VIRIDIS,
) -> bytes:
    """Render a 2D float32 array to an in-memory colormapped PNG at the response edge."""
    valid = ~np.isnan(arr)
    norm = np.zeros(arr.shape[:2], dtype=np.float32)
    if np.any(valid):
        norm[valid] = np.clip((arr[valid] - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(u8, colormap)
    ok, buf = cv2.imencode(".png", colored)
    if not ok:
        raise RuntimeError("Failed to encode colormapped PNG")
    return buf.tobytes()
