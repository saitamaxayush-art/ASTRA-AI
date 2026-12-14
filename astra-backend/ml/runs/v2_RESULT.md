# v2 Experiment Result (Negative Result — `rife_astra` v1 Retained)

**Date:** `2026-12-09`  
**Evaluation Scope:** VAL split only (`ml/splits/val.json`, `672` method-sample evaluations = `112` paired samples per method across `7` days; `test` split untouched).

---

## Frozen Selection Rule (`ml/runs/v2_selection_rule.md`, commit `346248e`)

A v2 candidate replaces v1 (`rife_astra`) only if ALL of these hold on VAL, using per-gap means (`20_min`, `30_min`, `60_min`):
- **a)** `RMSE (K)` is at most `0.10 K` worse than v1 at each of the `20`, `30`, and `60` minute gaps;
- **b)** `cold_pixel_rmse` (`ground truth < 235 K`) is at most `0.10 K` worse than v1 at each gap;
- **c)** `sharpness_ratio` is at least `0.05` higher than v1 at the `30` and `60` minute gaps;
- **d)** `laplacian_var_ratio` (not used in any loss) is also higher than v1;
- **e)** The paired `RMSE` difference vs `farneback_bi` (`95%` bootstrap CI over **DAYS**) is still entirely below zero;
- **f)** The 6 VAL image strips show no visible artifacts (checkerboard, halos, noise).

If several candidates pass, take the lowest 30-minute RMSE. If none passes, v1 stays and v2 is reported as a negative result.

---

## Checklist Table (VAL Per-Gap Means & Day-Bootstrap 95% CIs)

| Rule Item | `rife_astra` (`v1`, ref) | `rife_astra_v2a` (`best_composite`, step `20000`) | `rife_astra_v2b` (`best_composite`, step `12000`) |
|---|---|---|---|
| **a)** RMSE ≤ `v1 + 0.10 K` (`20/30/60`) | `1.40 / 1.81 / 2.95` | **PASS** (`1.40 / 1.81 / 2.97`) | **PASS** (`1.40 / 1.81 / 2.96`) |
| **b)** Cold RMSE `<235 K` ≤ `v1 + 0.10 K` (`20/30/60`) | `1.33 / 1.83 / 3.50` | **PASS** (`1.32 / 1.82 / 3.55`) | **PASS** (`1.33 / 1.83 / 3.54`) |
| **c)** SharpRatio ≥ `v1 + 0.05` (`30/60`) | `0.810 / 0.759` | **FAIL** (`0.811 / 0.759`) | **FAIL** (`0.811 / 0.755`) |
| **d)** LapVarRatio > `v1` (`20/30/60`) | `0.429 / 0.397 / 0.349` | **FAIL** (`0.431 / 0.398 / 0.349`) | **FAIL** (`0.431 / 0.398 / 0.345`) |
| **e)** 95% CI vs `farneback_bi` `< 0` | `[-0.725, -0.345]` | **PASS** (`[-0.702, -0.323]`) | **PASS** (`[-0.713, -0.324]`) |
| **f)** 6 VAL strips visually clean | Reference (`ml/results/val_strips_v2/`) | Saved (`ml/results/val_strips_v2/`) | Saved (`ml/results/val_strips_v2/`) |

**Decision:** Neither `rife_astra_v2a` nor `rife_astra_v2b` passed rules **c** and **d**. **`rife_astra` (`v1`) stays `"ready"`; both v2 candidates are marked `"archived"`.**

---

## Factual Summary (From Training Logs & VAL Sobel `L_grad`)

- **Training-log loss terms (`v2a`, `w = 0.074681` = `0.50x L1`):** `L_grad` on training batches decreased from `0.0767` (step `100`) to `0.0691` (best step `20000`, `w*L_grad = 0.00516`), while `L1` decreased from `0.0116` to `0.0102`, `Lap` from `0.0104` to `0.0092`, and `1-SSIM` from `0.0955` to `0.0784`. On the 64 fixed VAL samples during training, `Sharp` moved from `0.779` (step `1000`) to `0.783` (step `20000`) and `LapVar` from `0.373` to `0.375`.
- **Training-log loss terms (`v2b`, `w = 0.224051` = `1.50x L1`):** `L_grad` on training batches decreased from `0.0766` (step `100`) to `0.0709` (best step `12000`, `w*L_grad = 0.01589`) and `0.0690` (step `20000`). On the 64 fixed VAL samples during training, `Sharp` moved from `0.776` (step `1000`) to `0.781` (step `12000`) and `LapVar` from `0.371` to `0.372`.
- **VAL Sobel `L_grad` across `112` VAL samples (`[0, 1]` normalized, `170–340 K`):** `linear = 0.09685 ± 0.03040`, `rife = 0.06965 ± 0.02325`, `rife_astra (v1) = 0.05751 ± 0.01930`, `rife_astra_v2a = 0.05738 ± 0.01946`, `rife_astra_v2b = 0.05734 ± 0.01935`.
- **Conclusion:** Adding the Sobel gradient term (`0.5x` and `1.5x` of `L1`) had no measurable effect on VAL sharpness or gradient error beyond `v1` (`ΔL_grad <= 0.00017`, `ΔRMSE = +0.007 K`, `ΔSharpRatio <= 0.001`).
