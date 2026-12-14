# v2 Model Selection Rule (Committed Before Any v2 Training)

**Rule committed on:** `2026-12-08`  
**Scope:** Comparison of `rife_astra_v2a` and `rife_astra_v2b` (`best_composite` checkpoints) against `rife_astra` (v1) on the **VAL** split (`ml/splits/val.json`) only. The `test` split is untouched.

---

## Selection Rule

A v2 candidate replaces v1 (`rife_astra`) only if **ALL** of these hold on VAL, using per-gap means (`20_min`, `30_min`, `60_min`):

- **a)** `RMSE (K)` is at most `0.10 K` worse than v1 at each of the `20`, `30`, and `60` minute gaps (`v2_rmse <= v1_rmse + 0.10`);
- **b)** `cold_pixel_rmse` (ground truth `< 235 K`) is at most `0.10 K` worse than v1 at each gap (`v2_cold_rmse <= v1_cold_rmse + 0.10`);
- **c)** `sharpness_ratio` is at least `0.05` higher than v1 at the `30` and `60` minute gaps (`v2_sharpness >= v1_sharpness + 0.05`);
- **d)** `laplacian_var_ratio` (a metric not used in any training loss) is also higher than v1 (`v2_lap_var_ratio > v1_lap_var_ratio` at 20, 30, 60 min gaps);
- **e)** The paired `RMSE` difference vs `farneback_bi` (`95%` bootstrap CI over **DAYS**) is still entirely below zero (`ci_95_high_k < 0.0`);
- **f)** The 6 VAL image strips show no visible artifacts (checkerboard, halos, noise).

If several candidates pass, take the lowest 30-minute RMSE.  
If none passes, v1 stays and v2 is reported as a negative result.
