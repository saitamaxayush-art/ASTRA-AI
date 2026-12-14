# Model Card — `rife_astra` (`rife_ft_v425`)

*All training and checkpoint facts below are read exclusively from `ml/configs/rife_ft.yaml`, `ml/checkpoints/rife_ft_v425/best.pth`, `ml/runs/rife_ft_v425/train.log`, `ml/runs/rife_ft_v425/events.out.tfevents.*`, `ml/splits/train.json`, and `ml/cache/train/index.json`.*

---

## 1. Model & Training Summary

| Field | Value |
|---|---|
| **Base model & version** | Practical-RIFE `v4.25` (`ml/third_party/rife/train_log/flownet.pkl`, student-only IFNet) |
| **License** | MIT License (Copyright © 2021 hzwer, `ml/third_party/rife/LICENSE`) |
| **Normalization constants** | Fixed Kelvin range: `kelvin_min = 170.0 K`, `kelvin_max = 340.0 K`, `kelvin_span = 170.0 K`; `pad_multiple = 64`; `scale = 1.0` |
| **Training days / scenes** | `31` days / `31` scenes (`ml/splits/train.json`, `seed = 42`) |
| **Training crops & samples** | `3,897` cached crop locations (`ml/cache/train/index.json`), random `256×256` sub-crops, `20–60` min gaps; `320,000` sample draws (`20,000` steps × `batch_size 8` × `grad_accum_steps 2`); fixed `64` val samples (`val_samples = 64`) |
| **Steps & wall-clock hours** | `20,000` steps (`2026-12-07 16:00:30` to `16:51:45` = `51 min 15 s` / `0.854 hours`) |
| **Batch size** | `8` micro-batch × `2` gradient accumulation (`effective batch size = 16`) |
| **Learning rate & schedule** | `lr = 2.0e-5` (AdamW, `weight_decay = 1.0e-4`), `warmup_steps = 200` linear warmup + cosine decay (`min floor 0.05×`, final logged `lr = 1.00e-06`) |
| **Loss terms & weights** | `1.0 * L1 + 0.5 * Lap (3-level Laplacian pyramid L1) + 0.1 * (1 - SSIM)` |
| **Best step & val metrics** | **Step `13000`**: `val/rmse_k = 2.866 K` (`2.8658 K`), `MAE = 1.790 K`, `PSNR = 36.47 dB`, `SSIM = 0.9073` (refs: pretrained RIFE `3.410 K`, Farneback `4.800 K`) |
| **GPU** | **not recorded** in config/training/TensorBoard logs (`train.log` records `Peak VRAM: 0.91 GB | bf16=True`, `6.79 it/s` at step `13000`) |

### Known Limitations
- Single satellite (`GOES-16` ABI), single thermal IR band (`Channel 13`, `10.35 µm`), `45` total dataset days (`31` train / `7` val / `7` test), trained on `256×256` crops and evaluated on `512×512` crops across `20–60` minute gaps.
- Assumes smooth intermediate advection between `T0` and `T1`; cannot predict un-precursed convective initiation and smooths high-frequency gradients (`SharpRatio ≈ 0.74–0.81` vs `1.0`).

---

## 2. Validation Evaluation (`ml/results/eval_val_v2.json`, `672` evaluations, `512×512` crops, `170 K` range)

*`±` denotes standard deviation (`std`) across samples.*

| Method | Gap | N | RMSE (K) | Cold `<235K` (K) | SSIM | SharpRatio | LapVarRatio |
|---|---|---:|---:|---:|---:|---:|---:|
| `linear` | `20_min` | 14 | 3.70 ± 1.20 | 5.41 ± 1.89 | 0.851 ± 0.069 | 0.784 ± 0.023 | 0.510 ± 0.014 |
| `linear` | `30_min` | 28 | 4.27 ± 1.29 | 6.49 ± 2.40 | 0.829 ± 0.071 | 0.801 ± 0.016 | 0.562 ± 0.013 |
| `linear` | `60_min` | 70 | 5.47 ± 1.59 | 9.06 ± 4.11 | 0.792 ± 0.077 | 0.822 ± 0.044 | 0.616 ± 0.092 |
| `farneback_bi` | `20_min` | 14 | 1.57 ± 0.38 | 1.75 ± 0.61 | 0.965 ± 0.013 | 0.811 ± 0.014 | 0.373 ± 0.024 |
| `farneback_bi` | `30_min` | 28 | 2.15 ± 0.57 | 2.65 ± 0.80 | 0.942 ± 0.023 | 0.779 ± 0.020 | 0.343 ± 0.018 |
| `farneback_bi` | `60_min` | 70 | 3.62 ± 0.97 | 5.16 ± 1.41 | 0.877 ± 0.047 | 0.732 ± 0.043 | 0.338 ± 0.053 |
| `rife` | `20_min` | 14 | 1.66 ± 0.36 | 1.70 ± 0.66 | 0.959 ± 0.014 | 0.908 ± 0.016 | 0.855 ± 0.062 |
| `rife` | `30_min` | 28 | 2.21 ± 0.52 | 2.39 ± 0.89 | 0.937 ± 0.024 | 0.903 ± 0.016 | 0.806 ± 0.049 |
| `rife` | `60_min` | 70 | 3.55 ± 0.94 | 4.65 ± 1.47 | 0.873 ± 0.051 | 0.867 ± 0.041 | 0.685 ± 0.067 |
| **`rife_astra`** | `20_min` | 14 | **1.40 ± 0.33** | **1.33 ± 0.55** | **0.972 ± 0.010** | 0.833 ± 0.016 | 0.429 ± 0.041 |
| **`rife_astra`** | `30_min` | 28 | **1.81 ± 0.37** | **1.83 ± 0.76** | **0.957 ± 0.014** | 0.810 ± 0.017 | 0.397 ± 0.034 |
| **`rife_astra`** | `60_min` | 70 | **2.95 ± 0.72** | **3.50 ± 1.13** | **0.908 ± 0.036** | 0.759 ± 0.051 | 0.349 ± 0.064 |

---

## 3. Final Held-Out Test Evaluation (`ml/results/final/results.json`, `784` evaluations, `512×512` crops, `170 K` range)

*`±` denotes standard deviation (`std`) across samples.*

| Method | Gap | N | RMSE (K) | Cold `<235K` (K) | SSIM | SharpRatio | LapVarRatio |
|---|---|---:|---:|---:|---:|---:|---:|
| `linear` | `20_min` | 14 | 3.14 ± 0.86 | 4.82 ± 2.61 | 0.886 ± 0.043 | 0.799 ± 0.027 | 0.527 ± 0.024 |
| `linear` | `30_min` | 28 | 3.64 ± 0.88 | 5.77 ± 2.89 | 0.867 ± 0.043 | 0.813 ± 0.019 | 0.576 ± 0.021 |
| `linear` | `60_min` | 70 | 4.68 ± 1.09 | 7.72 ± 3.51 | 0.834 ± 0.050 | 0.832 ± 0.043 | 0.629 ± 0.092 |
| `farneback` | `20_min` | 14 | 2.49 ± 0.56 | 2.78 ± 1.07 | 0.938 ± 0.017 | 0.915 ± 0.016 | 0.574 ± 0.032 |
| `farneback` | `30_min` | 28 | 3.38 ± 1.02 | 4.42 ± 2.36 | 0.901 ± 0.036 | 0.913 ± 0.020 | 0.589 ± 0.049 |
| `farneback` | `60_min` | 70 | 5.35 ± 1.54 | 7.85 ± 3.91 | 0.830 ± 0.056 | 0.903 ± 0.033 | 0.616 ± 0.083 |
| `farneback_bi` | `20_min` | 14 | 1.64 ± 0.32 | 1.90 ± 0.64 | 0.959 ± 0.013 | 0.791 ± 0.026 | 0.348 ± 0.028 |
| `farneback_bi` | `30_min` | 28 | 2.22 ± 0.43 | 2.94 ± 1.00 | 0.937 ± 0.018 | 0.765 ± 0.027 | 0.333 ± 0.027 |
| `farneback_bi` | `60_min` | 70 | 3.68 ± 0.91 | 5.48 ± 1.94 | 0.878 ± 0.038 | 0.737 ± 0.047 | 0.349 ± 0.059 |
| `raft` | `20_min` | 14 | 2.69 ± 0.40 | 3.21 ± 1.35 | 0.927 ± 0.018 | 0.915 ± 0.017 | 0.563 ± 0.040 |
| `raft` | `30_min` | 28 | 3.56 ± 0.91 | 4.66 ± 2.37 | 0.892 ± 0.038 | 0.915 ± 0.020 | 0.566 ± 0.038 |
| `raft` | `60_min` | 70 | 5.67 ± 1.70 | 9.25 ± 5.78 | 0.822 ± 0.062 | 0.915 ± 0.037 | 0.610 ± 0.115 |
| `raft_bi` | `20_min` | 14 | 1.87 ± 0.34 | 2.20 ± 0.94 | 0.950 ± 0.014 | 0.740 ± 0.033 | 0.279 ± 0.033 |
| `raft_bi` | `30_min` | 28 | 2.48 ± 0.45 | 3.21 ± 1.12 | 0.925 ± 0.020 | 0.721 ± 0.039 | 0.296 ± 0.054 |
| `raft_bi` | `60_min` | 70 | 4.18 ± 0.92 | 6.90 ± 3.38 | 0.858 ± 0.042 | 0.743 ± 0.061 | 0.403 ± 0.097 |
| `rife` | `20_min` | 14 | 1.76 ± 0.32 | 1.73 ± 0.83 | 0.952 ± 0.014 | 0.907 ± 0.014 | 0.861 ± 0.037 |
| `rife` | `30_min` | 28 | 2.27 ± 0.33 | 2.37 ± 0.79 | 0.930 ± 0.018 | 0.902 ± 0.012 | 0.812 ± 0.039 |
| `rife` | `60_min` | 70 | 3.60 ± 0.85 | 4.82 ± 2.18 | 0.874 ± 0.038 | 0.866 ± 0.039 | 0.693 ± 0.072 |
| **`rife_astra`** | `20_min` | 14 | **1.44 ± 0.27** | **1.33 ± 0.51** | **0.968 ± 0.010** | 0.814 ± 0.019 | 0.391 ± 0.036 |
| **`rife_astra`** | `30_min` | 28 | **1.90 ± 0.29** | **1.91 ± 0.72** | **0.950 ± 0.012** | 0.791 ± 0.017 | 0.367 ± 0.028 |
| **`rife_astra`** | `60_min` | 70 | **3.05 ± 0.66** | **3.42 ± 1.25** | **0.902 ± 0.030** | 0.741 ± 0.054 | 0.330 ± 0.063 |

### Paired Test Comparisons (`95%` Bootstrap CI over `7` Test Days)

| Comparison (`A` vs `B`) | Pairs | Days | Mean ΔRMSE (K) | 95% CI (K) | Win Fraction (`A < B`) |
|---|---:|---:|---:|---:|---:|
| `rife_astra` vs `rife` | 112 | 7 | **-0.474** | **[-0.558, -0.409]** | **1.000** |
| `rife_astra` vs `farneback_bi` | 112 | 7 | **-0.503** | **[-0.663, -0.370]** | **0.991** |
| `rife` vs `linear` | 112 | 7 | **-1.194** | **[-1.539, -0.899]** | **1.000** |
