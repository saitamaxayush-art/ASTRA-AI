# ASTRA Backend -> Frontend Handoff Guide

**Repository:** `d:\EDI\astra-backend`  
**Git Commit:** `c9c7ce3c41c3519c9a776b1faf328c46b097b95a` (`master`)  
**Generated:** `2026-12-08T16:53:18+05:30`  
**OpenAPI Specification:** [`docs/openapi.json`](./openapi.json)  
**Recorded API Examples:** [`docs/api_examples/`](./api_examples/) *(Every file in `docs/api_examples/` is a recording of real backend output from a running `uvicorn` instance on `127.0.0.1:8000`, stamped with `_recorded_from`.)*

---

## A. Product Overview

**ASTRA** (Atmospheric State Temporal Reconstruction using AI) takes two real geostationary weather satellite infrared scans (`T0` and `T1`) from **NOAA GOES-16 ABI Channel 13 (10.35 µm)** and reconstructs intermediate frames at normalized timestamps `t` between `0.0` and `1.0`. When a real intermediate scan was withheld between `T0` and `T1`, ASTRA compares the reconstruction against that withheld **ground truth** scan in **Kelvin (K)** at native sensor resolution.

### Who Uses It
- Atmospheric / remote-sensing researchers, university EDI reviewers, and ML engineers inspecting cloud advection and brightness-temperature evolution between 20–60 minute geostationary scan gaps.

### Three Non-Negotiable UI Rules
1. **Badge every image `OBSERVED` or `RECONSTRUCTED`:** Use the backend's `"kind"` field (`"observed"` or `"reconstructed"`). Never display a reconstructed image without clearly distinguishing it from real satellite observations.
2. **Always show units (`Kelvin` / `K`) and resolution (`bbox_size` in native pixels, e.g. `256×256 px` or `512×512 px`):** Also state the evaluation data range (`170 K`, spanning `170.0–340.0 K`) wherever metrics appear.
3. **Never show fabricated content:** Every number, image, scene, method status, and benchmark table must come from the backend API. When the backend is unreachable or an endpoint returns no data, display an honest `"Backend offline"`, loading, or empty/error state — never placeholder numbers or synthetic images.

---

## B. Glossary

- **Scene / Day Block:** A contiguous sequence of consecutive UTC hours from `data/raw/manifest.json`, grouped automatically by `list_scenes()` (e.g. `2024-01-05_00__to__2024-01-05_01`, containing `12` scans across `2` hours).
- **Scan:** A single full-disk GOES-16 ABI-L2-CMIPF Band 13 capture (`5424 × 5424` native pixels), stored as compressed `uint16 = round((K - 150) * 100)` and decoded to `float32` Kelvin.
- **T0 / T1:** The user-selected start scan index (`t0_scan`, `t = 0.0`) and end scan index (`t1_scan`, `t = 1.0`, must satisfy `t1_scan > t0_scan`).
- **Ground Truth (`ground_truths`):** Any real observed scan strictly between `t0_scan` and `t1_scan`. Each has `true_t = (scan_time - t0_time) / (t1_time - t0_time)`.
- **`t`:** Normalized interpolation fraction in `(0.0, 1.0)` (e.g., `0.5` for 1 frame; `[0.25, 0.5, 0.75]` for 3 frames). Metrics and residual maps are computed only when `|t - true_t| <= 1e-3`.
- **`bbox` (Bounding Box):** `[y0, x0, y1, x1]` — **row-major (`top, left, bottom, right`) in native `5424 × 5424` full-disk pixels**.
  - Backend limits: `MIN_CROP_SIZE = 128`, `MAX_CROP_SIZE = 1024` px per side (`app/data/dataset_v2.py`). Recommended UI limits: `256` to `1024` px.
  - Preview scale factor: `scale = preview_size / 5424` (for default `size=1024`, `scale = 1024 / 5424 ≈ 0.18879`).
  - Conversion formula from preview click/drag coordinates `(px_x, px_y)` to native coordinates:
    `native_x = round(px_x * (5424 / preview_size))`, `native_y = round(px_y * (5424 / preview_size))`.
- **Gap (`gaps_minutes`):** Minutes elapsed between consecutive scans in a scene (typically `10` min for GOES-16 full-disk). Selecting `t0_scan=0, t1_scan=3` spans `30` min; `0` to `6` spans `60` min.
- **`kind`:** Frame or method provenance category:
  - Frame `kind`: `"observed"` or `"reconstructed"`.
  - Method `kind`: `"baseline"`, `"classical"`, `"pretrained"`, or `"trained"`.
- **Status flags (`quality_status`, `status`):**
  - Scan `quality_status` (from `data/quality/scan_quality.json`): `"ok"`, `"ok_masked"`, `"bad_pixels"`, or `"dropout"`.
  - Method `status` (from `GET /methods`): `"ready"`, `"legacy"`, `"training"`, or `"planned"`.
- **`cached`:** Boolean on reconstruction results (`true` if served from `_RECONSTRUCT_V2_CACHE` in memory or preloaded `data/demo_cache/demo_cache.json`).
- **`heuristic`:** Explicitly marks the spatial confidence map (`exp(-|warped_0(t) - warped_1(1-t)| / 10 K)`), because it is a flow-consistency heuristic rather than a calibrated physical uncertainty.
- **`legacy`:** Old 8-bit per-scan-normalized models (`raft_refined`, `direct_synthesis`) and `sample_data/triplets/` routes. They cannot run on Kelvin crops (backend returns HTTP `422`).

---

## C. Required Frontend Features & Backend Support Matrix

| # | Feature | User Action | Endpoints | Must Show & States | Backend Support |
|---|---|---|---|---|---|
| 1 | **Landing page** | Reads overview & benchmark summary, clicks CTA to Studio | `GET /results`, `GET /health` | Honest headline, single CTA to `/studio`, 3-step "how it works", "what we measured" from `/results` (or `"Results pending"` / `"Backend offline"`). | **Yes** |
| 2 | **Studio scene library** | Browses day blocks, inspects scan timestamps & quality badges | `GET /scenes`, `GET /scenes/{id}/preview` | Scene date, scan count, `gaps_minutes`, scan list with `quality_status` badges; loading skeleton, empty, offline error. | **Yes** *(no pre-built per-scene thumbnail field on `/scenes`; use `/scenes/{id}/preview?scan=0&size=256`)* |
| 3 | **Region selector** | Drags a box (`256–1024` native px) on full-disk preview, confirms | `GET /scenes/{id}/preview`, `POST /region` | Live native pixel width×height readout, cropped `OBSERVED` `T0`/`T1`/GTs; `422` error banner if region hits space/bad pixels. | **Yes** |
| 4 | **Method picker** | Selects 1+ methods for side-by-side comparison | `GET /methods` | Method `name`, `kind`, `status`; grey out `legacy`/`training`/`planned` with `notes`. | **Yes** |
| 5 | **In-between count & Run** | Picks `1`, `3`, or `9` frames (`t_values`), clicks Run | `POST /reconstruct` | Progress/skeleton during inference, `422`/`500` error toast/alert. | **Yes** |
| 6 | **Viewer** | Switches single, side-by-side, swipe slider, flicker, zoom/pan, GT toggle | `POST /region`, `POST /reconstruct` | `OBSERVED` vs `RECONSTRUCTED` badge on every frame; Ground Truth toggle only when `ground_truth_matched === true`. | **Yes** *(viewer modes are client-side UI over returned PNGs)* |
| 7 | **Timeline** | Scrubs, plays/pauses, toggles loop & speed (`0.5×/1×/2×`), `Space`/`←`/`→` | `POST /region`, `POST /reconstruct` | Observed `T0`/`T1` keyframes visually distinct from reconstructed intermediate steps. | **Yes** |
| 8 | **Analysis drawer** | Inspects Metrics, Residual, Confidence, Provenance, Export | `POST /reconstruct`, `POST /export` | Kelvin metrics table (`RMSE`, `MAE`, `SSIM`, `PSNR`, `Cold <235 K`), residual heatmap + Kelvin legend (only when GT exists), heuristic confidence + Spearman, provenance (`cached`, `model_version`), export buttons. | **Yes** *(Note: `time_computed` is not returned by `POST /reconstruct`, record client timestamp on response)* |
| 9 | **Results page** | Inspects benchmark table, charts, limitations | `GET /results` | Error by method per motion bin (`low`, `medium`, `high`), Kelvin units, `512×512` crops, limitations list; `"Results not available yet"` on `404`/offline. | **Partial** *(has `summary_by_method_and_motion_bin` & `samples` with `interval`; does **not** return precomputed `gap` summary, paired differences, or training curve arrays — see Section I)* |
| 10 | **Method page** | Reads plain-language explanation & failure modes per method | `GET /methods` (optional) | Plain-language how-it-works + where-it-fails for `linear`, `farneback`, `raft`, `rife`, `rife_astra`. | **Yes** *(static prose + `/methods` metadata)* |
| 11 | **Demo mode** | Clicks a cached demo scene shortcut | `GET /demo-scenes`, `POST /region`, `POST /reconstruct` | Clearly badged `"cached, illustrative"` (`note: "illustrative, not an evaluation"`). | **Yes** |
| 12 | **System status** | Sees backend health indicator in header/Studio | `GET /health` | Online/offline badge, `device` (`cuda`/`cpu`), `data_loaded`, `num_scenes`. | **Yes** |
| 13 | **Export** | Downloads `.gif`, `.png`, or `.json` | `POST /export` | Trigger file download from `Content-Disposition` filename; loading/error toast. | **Yes** |
| 14 | **About** | Reads data source & open-source attributions | Static | NOAA GOES-16 ABI Band 13 (`noaa-goes16` S3), Practical-RIFE (MIT License, Copyright 2021 hzwer), torchvision RAFT-Small. | **Yes** |

---

## D. API Reference (Verified Against Running Backend)

All API v2 routes are mounted at both `/` and `/api` (e.g. `GET /health` and `GET /api/health`).

### 1. `GET /health` — *implemented and tested*
- **Parameters:** None.
- **Latency:** `95.4 ms` warm (`~8.2 s` on very first cold call after server boot while lazy-loading status).
- **Caching:** Inspects live in-memory state (`_RECONSTRUCT_V2_CACHE`, `_DEMO_CACHE_LOADED`).
- **Response fields:** `status` (`"ok"`), `data_loaded` (`bool`), `num_scenes` (`int`, `45`), `device` (`"cuda"` or `"cpu"`), `astra_device_env` (`str`), `gpu_available` (`bool`), `gpu_name` (`str | null`), `quality_summary` (`{ok, ok_masked, bad_pixels, dropout}`), `models_loaded` (`list`), `checkpoints_loaded` (`dict`), `ready_methods` (`list[str]`), `cache_status` (`{in_memory_entries, demo_cache_ready, demo_cache_entries}`).
- **Example:** [`docs/api_examples/health.json`](./api_examples/health.json)

### 2. `GET /methods` — *implemented and tested*
- **Parameters:** None.
- **Latency:** `1.2 ms`.
- **Response fields:** `{ "methods": [ { id, name, description, kind, status, notes, ...optional model card fields for rife_astra: rife_version, normalization, training_days, checkpoint_step, best_val_rmse_k, training_config } ] }`.
- **Example:** [`docs/api_examples/methods.json`](./api_examples/methods.json)

### 3. `GET /scenes` — *implemented and tested*
- **Parameters:** None.
- **Latency:** `246.9 ms` (`66,008` bytes across `45` scenes).
- **Response fields:** `{ "total": int, "scenes": [ { id, date, hours, scan_count, gaps_minutes, scans: [ { scan_index, hour_id, timestamp_start, quality_status } ] } ] }`.
- **Errors:** `500` if `data/raw/manifest.json` cannot be read.
- **Example:** [`docs/api_examples/scenes.json`](./api_examples/scenes.json) *(truncated to first 5 of 45 scenes in example file to stay under 300 KB)*.

### 4. `GET /demo-scenes` — *implemented and tested*
- **Parameters:** None.
- **Latency:** `81.9 ms`.
- **Response fields:** `{ "note": "illustrative, not an evaluation", "methods": list[str], "t_values": list[float], "scenes": [ { scene_category, scene_id, t0_scan, t1_scan, bbox, mean_motion_px, farneback_mse_t13, note } ] }`.
- **Example:** [`docs/api_examples/demo_scenes.json`](./api_examples/demo_scenes.json)

### 5. `GET /scenes/{scene_id}/preview` — *implemented and tested*
- **Parameters (Query):** `scan` (`int`, default `0`), `size` (`int`, default `1024`, downscaled square PNG dimension).
- **Latency:** `586.4 ms` at `size=256` (`33,288` bytes PNG).
- **Response:** Binary `image/png` with headers `X-Display-Mapping-Min-K: 170.0`, `X-Display-Mapping-Max-K: 340.0`, `X-Display-Mapping-Inverted: true`, `X-Display-Only: true`, `X-Frame-Kind: observed`.
- **Errors:** `404` if `scene_id` missing; `422` if `scan` out of range.
- **Example:** [`docs/api_examples/scene_preview.json`](./api_examples/scene_preview.json)

### 6. `POST /region` — *implemented and tested*
- **Request JSON:** `{ scene_id: str, t0_scan: int, t1_scan: int, bbox: [y0, x0, y1, x1], include_png: bool (default true) }`.
- **Latency:** `1,630.7 ms` for `256×256` crop.
- **Response fields:** `scene_id`, `bbox`, `bbox_size` (`[H, W]`), `region_size` (`[H, W]`), `n_pixels` (`int`), `units` (`"K"`), `data_range_kelvin` (`170.0`), `t0` (`{ kind: "observed", scene_scan_index, timestamp_start, min_kelvin, max_kelvin, valid_pixels, t: 0.0, image, display_mapping }`), `t1` (same with `t: 1.0`), `ground_truths` (`list` of `{ ..., true_t, image, display_mapping }`).
- **Errors:** `404` unknown `scene_id`; `422` if `bbox` side `< 128` or `> 1024`, out of bounds, `t1_scan <= t0_scan`, scan has `dropout`/`bad_pixels`, or crop contains invalid pixels (`>= 341 K` / off-Earth).
- **Example:** [`docs/api_examples/region.json`](./api_examples/region.json)

### 7. `POST /reconstruct` — *implemented and tested*
- **Request JSON:** `{ scene_id: str, t0_scan: int, t1_scan: int, bbox: [y0, x0, y1, x1], methods: list[str], t_values: list[float] (each in (0, 1)), include_png: bool (default true) }`.
- **Latency:** `1,389.5 ms` (`256×256`, 3 methods: `linear`, `farneback`, `rife_astra`, 1 `t` value); `1,377.9 ms` on repeat call (model output cached in `_RECONSTRUCT_V2_CACHE`; disk `.npz` crop validation still runs per request).
- **Caching key:** `(scene_id, t0_scan, t1_scan, bbox_tuple, method, round(t, 6), model_version)`.
- **Response fields:** Top-level `scene_id`, `t0_scan`, `t1_scan`, `bbox`, `bbox_size`, `region_size`, `n_pixels`, `units: "K"`, `data_range_kelvin: 170.0`, `results: [ { kind: "reconstructed", method, model_version, t, cached, min_kelvin, max_kelvin, method_metadata, ground_truth_matched, metrics: { mse, rmse, mae, psnr_db, ssim, cold_pixel_rmse, cold_pixels_count, cold_pixel_threshold_k, n_pixels, units, data_range_kelvin } | { mse: null, ..., reason }, confidence: { label: "heuristic", method, mean, min, max, image, display_mapping }, residual: { units: "K", min_error_k, max_error_k, mean_error_k, image, display_mapping } | null, spearman_confidence_error: float | null, image, display_mapping } ]`.
- **Errors:** `404` unknown scene; `422` invalid bbox/scans/bad pixels, unknown method, or `legacy` method (`raft_refined`, `direct_synthesis`).
- **Example:** [`docs/api_examples/reconstruct.json`](./api_examples/reconstruct.json) *(base64 PNG URIs truncated in example file to stay under 300 KB)*.

### 8. `POST /export` — *implemented and tested*
- **Request JSON:** `{ scene_id: str, t0_scan: int, t1_scan: int, bbox: [y0, x0, y1, x1], method: str, t_values: list[float], format: "gif" | "png" | "json" }`.
- **Latency & Output:** `json`: `1,400.9 ms` (`472,967` bytes); `png`: `1,520.7 ms` (`21,851` bytes); `gif`: `1,570.8 ms` (`96,005` bytes).
- **Headers:** `Content-Disposition: attachment; filename="..."` plus `X-Display-Mapping-*` headers for `png`/`gif`.
- **Example:** [`docs/api_examples/export_json.json`](./api_examples/export_json.json)

### 9. `GET /results` — *implemented and tested*
- **Parameters:** None.
- **Latency:** `59.5 ms` (`273,289` bytes).
- **Behavior:** Reads `ml/results/eval_test_final.json` (falling back to `eval_test.json`, `eval_val.json`, or `404` if none exist).
- **Example:** [`docs/api_examples/results.json`](./api_examples/results.json) *(samples array truncated to first 5 of 560 samples in example file to stay under 300 KB)*.

### Error Bodies Reference
Recorded real `404` and `422` JSON responses (`{"detail": "..."}`) are saved in [`docs/api_examples/errors.json`](./api_examples/errors.json). If the backend is stopped/unreachable, browser `fetch()` throws a network `TypeError` — treat this as `"Backend offline"`.

### Legacy v1 Endpoints (8-bit Normalized, Not for Kelvin UI)
Still mounted in `app/api/routes.py` for backward compatibility: `GET /triplets`, `GET /triplets/{triplet_id}/thumbnail`, `GET /sample-pair`, `POST /generate`, `POST /sequence`, `GET /benchmark`, `GET /neural-synthesis/samples`, `GET /goes/status`, `GET /goes/query-scans`, `POST /goes/fetch-triplet`.

---

## E. Image Handling & Coordinate Alignment

- **Encoding:** Preview endpoint returns raw `image/png` bytes. `/region` and `/reconstruct` return `data:image/png;base64,...` data URIs when `include_png=true`.
- **Display Mapping:** All grayscale satellite frames use fixed range **`170.0 K` to `340.0 K`** (`170.0 K` span) with **`inverted = true`** so cold high-altitude cloud tops render bright (`255`) and warm surfaces render dark (`0`). Always label displays `"Display only (170–340 K, cold=bright)"`.
- **Colormaps:** Residual maps use OpenCV `COLORMAP_TURBO` (`0 K` to `max_error_k` K); heuristic confidence maps use `COLORMAP_VIRIDIS` (`0.0` to `1.0`).
- **Coordinate Conversion:**
  - Full-disk native shape: `5424 × 5424` px.
  - Given preview `size` (e.g. `1024`), scale is `1024 / 5424`.
  - To convert a preview box `(px_x0, px_y0, px_x1, px_y1)` to native `bbox = [y0, x0, y1, x1]`:
    `y0 = round(px_y0 * 5424 / size)`, `x0 = round(px_x0 * 5424 / size)`, `y1 = y0 + native_h`, `x1 = x0 + native_w`.

---

## F. Methods Catalogue, Model Card (`rife_astra`) & Credits

### Methods Catalogue (`GET /methods`)
- **`linear`** (`kind: baseline`, `status: ready`): Linear pixel cross-dissolve between `T0` and `T1` in Kelvin.
- **`farneback`** (`kind: classical`, `status: ready`): Farneback dense optical flow on jointly normalized 8-bit view + forward warp of float32 Kelvin `T0`.
- **`raft`** (`kind: pretrained`, `status: ready`): Pretrained torchvision `raft_small` optical flow + forward warp in Kelvin (downscales internally if `max(H, W) > 1024`).
- **`rife`** (`kind: pretrained`, `status: ready`): Pretrained Practical-RIFE v4.25 (`flownet.pkl`) in `fp32` on `170.0–340.0 K`, padded to multiple of `64`.
- **`rife_astra`** (`kind: trained`, `status: ready`): Fine-tuned Practical-RIFE v4.25 on `31` GOES-16 Kelvin training days (student-only, `fp32`).
- **`raft_refined` & `direct_synthesis`** (`kind: trained`, `status: legacy`): Legacy 8-bit models without stored normalization constants; rejected with `422` on Kelvin crops.

### Model Card: `rife_astra` (Verified from `ml/configs/rife_ft.yaml` & `ml/runs/rife_ft_v425/train.log`)
- **Base Architecture:** Practical-RIFE v4.25 (`ml/third_party/rife/train_log`), student-only (`fp32` inference, `use_bf16: true` during training).
- **Checkpoint:** `ml/checkpoints/rife_ft_v425/best.pth` (`model_version: "rife-astra-v4.25-step13000"`).
- **Training Data:** `31` training days (`ml/splits/train.json`), `7` validation days (`val.json`), `7` test days (`test.json`), `256×256` crops, gaps `20–60` minutes (`seed: 42`).
- **Normalization:** Fixed `kelvin_min: 170.0`, `kelvin_max: 340.0`, `kelvin_span: 170.0`, `pad_multiple: 64`.
- **Optimizer & Loss:** `batch_size: 8`, `grad_accum_steps: 2`, `lr: 2.0e-5`, `weight_decay: 1.0e-4`, `warmup_steps: 200`, `max_steps: 20000`, loss `1.0 * L1 + 0.5 * Lap + 0.1 * SSIM`.
- **Recorded Validation:** Best checkpoint saved at step `13000` with `best_val_rmse_k = 2.866 K`; final log at step `20000` recorded `RMSE=2.872 K` (`ref_RIFE=3.410 K`, `ref_FB=4.800 K`), `MAE=1.792 K`, `PSNR=36.46 dB`, `SSIM=0.9072`.
- **Hardware / Wall-clock Time:** Not recorded in `train.log` or `rife_ft.yaml`.

### Credits
- **Satellite Data:** NOAA GOES-16 ABI-L2-CMIPF Band 13 (`noaa-goes16` public AWS S3 bucket).
- **Practical-RIFE v4.25:** MIT License, Copyright (c) 2021 hzwer (`ml/third_party/rife/LICENSE`).
- **RAFT-Small:** `torchvision.models.optical_flow.raft_small`.

---

## G. Metrics Definitions & `GET /results` Schema

### Plain-Language Metrics (All in Kelvin on Valid Pixels)
- **MSE (`K²`):** Mean squared difference `(pred - gt)²`.
- **RMSE (`K`):** `sqrt(MSE)` — average error magnitude penalizing large outliers.
- **MAE (`K`):** Mean absolute error `|pred - gt|` in Kelvin.
- **PSNR (`dB`):** `10 * log10(170.0² / MSE)` using fixed `170.0 K` (`170–340 K`) span.
- **SSIM:** Structural Similarity (`skimage.metrics.structural_similarity`, `data_range = 170.0 K`).
- **Cold-Pixel RMSE (`K`):** RMSE computed only on pixels where `gt < 235.0 K` (convective cloud tops); `null` if `0` cold pixels exist in the crop.
- **Confidence Heuristic (`[0, 1]`):** `exp(-|warped_0(t) - warped_1(1-t)| / 10 K)` (or `exp(-|f0 - f1| / 10 K)` for `linear`). Checked via **Spearman rank correlation** against true pixel error `|pred - gt|` (negative values indicate lower confidence correlates with higher error).

### `GET /results` Schema (`eval_test_final.json`)
Top-level keys: `split` (`"test"`), `final` (`true`), `seed` (`42`), `created_at`, `units` (`"K"`), `data_range_kelvin` (`170.0`), `total_samples` (`560`), `provenance` (`{python, packages, git_commit, git_dirty}`), `summary_by_method_and_motion_bin` (`{ [method]: { "low (<5 px)" | "medium (5-12 px)" | "high (>=12 px)": { n, mse, rmse, mae, psnr_db, ssim, cold_pixel_rmse, spearman_confidence_error } } }` where each metric is `{ mean, std }`), and `samples` (`list[dict]` with `scene_id`, `crop_index`, `bbox`, `interval`, `t0_scan`, `t1_scan`, `gt_scan`, `t`, `motion_mag_px`, `motion_bin`, `method`, `model_version`, and metric floats).

---

## H. Running the Backend, Environment Variables & Offline Dev

### Run Locally (Windows)
From `d:\EDI\astra-backend` (with `.venv` activated):
```bat
run.bat
```
Or directly:
```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Required on disk: `data/raw/manifest.json` + `.npz`/`.json` scans (`45` days), `data/quality/scan_quality.json`, `ml/checkpoints/rife_ft_v425/best.pth`, `ml/third_party/rife/train_log/flownet.pkl`, `ml/results/eval_test_final.json`, and `data/demo_cache/demo_cache.json`.

### Environment Variables
- `ASTRA_DEVICE`: `"cuda"` (default, falls back to CPU if CUDA unavailable) or `"cpu"`.
- `ASTRA_CORS_ORIGINS`: Comma-separated list of extra allowed frontend origins merged with defaults (`localhost:5173`, `localhost:5174`, `localhost:3000`), e.g.:
  ```powershell
  $env:ASTRA_CORS_ORIGINS = "http://localhost:5175,http://192.168.1.42:5173"
  ```

### Sharing on Local Network (LAN Only)
Bind `uvicorn --host 0.0.0.0 --port 8000`, set `ASTRA_CORS_ORIGINS` to your friend's frontend URL (`http://<YOUR_LAN_IP>:5173`), and have them point `VITE_API_URL=http://<YOUR_LAN_IP>:8000`. **Warning:** Do not expose port `8000` to the public internet (no authentication or rate limiting is built in).

### Offline Frontend Development Aid
You may temporarily load the JSON files in `docs/api_examples/` inside local dev fixtures while building UI layouts offline — **only as a development aid**, never shipped as mock data in the product.

---

## I. Known Limitations & Not-Yet-Implemented Items

1. **Dataset scope:** Single satellite (`GOES-16`), `45` days (`31` train / `7` val / `7` test), single band (`ABI Channel 13`, `10.35 µm`), `512×512` evaluation crops, `20–60` minute gaps.
2. **`GET /results` gaps:** `summary_by_method_and_motion_bin` aggregates by motion bin only. It does **not** return pre-aggregated `interval` (`20_min`/`30_min`/`60_min`) tables, paired method difference tests, or training loss curve arrays (the frontend can compute `interval` grouping client-side from `samples` if desired, or omit training curves).
3. **`time_computed`:** `POST /reconstruct` does not return a `time_computed` field; the UI should capture the response timestamp client-side for live runs.
4. **Scene thumbnails:** `GET /scenes` does not include thumbnail data URIs; request `GET /scenes/{id}/preview?scan=0&size=256`.
5. **GPU OOM / CPU fallback:** Large crops (`1024×1024`) with `raft` or `rife_astra` on low-VRAM GPUs may trigger CUDA errors (`500`); set `ASTRA_DEVICE=cpu` if needed.

---

## J. Provenance of This Document
- **Date:** `2026-12-08T16:53:18+05:30`
- **Git Commit:** `c9c7ce3c41c3519c9a776b1faf328c46b097b95a` (`master`)
