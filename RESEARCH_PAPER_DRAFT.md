# ASTRA: Temporal Reconstruction of GOES-16 Channel 13 Brightness Temperatures in Native Kelvin Using Fine-Tuned Intermediate Flow Estimation

**Authors:** Vedant Jaiswal et al. (Engineering Design & Innovation · Group 17, Department of Computer Engineering, Vishwakarma Institute of Technology, Pune)  
**Target Domain:** Geostationary Satellite Infrared Temporal Interpolation & Scientific Visualization  

---

## Abstract

Geostationary meteorological imagers such as the NOAA GOES-16 Advanced Baseline Imager (ABI) provide full-disk thermal infrared observations every 10 minutes, leaving sub-interval cloud motion and convective evolution unobserved during 20–60 minute gaps or scan dropouts. We present **ASTRA** (*Atmospheric State Temporal Reconstruction using AI*), an end-to-end system and empirical benchmark for reconstructing intermediate GOES-16 ABI Channel 13 (`10.35 µm`) frames directly in **native float32 Kelvin (K)** at sensor resolution (`512 × 512` crops, `170 K` evaluation span across `170–340 K`). We curate a 45-day, date-split dataset (`31` training, `7` validation, `7` held-out test days; `534` scans total) and evaluate seven reconstruction methods: linear pixel blending, one-sided and bidirectional classical Farneback optical flow (`farneback`, `farneback_bi`), one-sided and bidirectional pretrained RAFT-Small (`raft`, `raft_bi`), pretrained Practical-RIFE v4.25 (`rife`), and a student-only Kelvin fine-tuned RIFE model (`rife_astra`). On the held-out test split (`784` evaluations across `20`, `30`, and `60` minute gaps), `rife_astra` achieves the lowest error across every gap (`1.44 ± 0.27 K`, `1.90 ± 0.29 K`, and `3.05 ± 0.66 K` RMSE) and convective cold-pixel `< 235 K` RMSE (`1.33`, `1.91`, and `3.42 K`), outperforming both pretrained `rife` (`-0.474 K`, 95% day-bootstrap CI `[-0.558, -0.409] K`, `100%` win fraction) and `farneback_bi` (`-0.503 K`, 95% CI `[-0.663, -0.370] K`, `99.1%` win fraction). We also report a pre-registered negative ablation (`v2a`/`v2b`) adding a Sobel gradient loss (`0.5×` and `1.5×` of `L1`), which failed to improve sharpness (`+0.05` target) or Laplacian-variance ratio over `v1` on validation, and release a FastAPI + React/TypeScript web studio that strictly distinguishes observed from reconstructed frames.

---

## 1. Introduction

High-frequency geostationary thermal infrared observations from the GOES-R Advanced Baseline Imager (ABI) are essential for monitoring deep convection, overshooting tops, and tropical cyclone evolution day and night [1, 3, 4]. While GOES-16 ABI full-disk Mode 6 scans arrive every 10 minutes [1], operational analyses, scan dropouts, and multi-satellite compositing frequently encounter 20–60 minute temporal gaps during which fast-moving cloud boundaries (`>= 12 px`) displace substantially.

Two pitfalls commonly undermine learned temporal interpolation for satellite imagery:
1. **Per-scan 8-bit normalization leakage:** Scaling each scan independently to `[0, 255]` discards absolute brightness temperature in Kelvin, prevents calibrated cold-cloud (`< 235 K`) evaluation, and introduces train/inference mismatch if normalization constants are not stored.
2. **Resolution and split leakage:** Downsampling full-disk `5424 × 5424` imagery or splitting random patches across the same storm days artificially inflates PSNR/SSIM and leaks temporal autocorrelation between training and test sets.

ASTRA addresses these issues with three contributions:
- **Kelvin-Native Date-Split Benchmark:** A 45-day GOES-16 ABI-L2-CMIPF Band 13 (`10.35 µm`) dataset stored as lossless-quantized `uint16` (`round((K - 150) * 100)`), split strictly by UTC date (`31` train / `7` val / `7` test days, zero overlap), and scored on native-resolution `512 × 512` crops across `20`, `30`, and `60` minute gaps using real withheld intermediate scans as ground truth.
- **Bidirectional Classical/Optical Flow & Student-Only Kelvin RIFE:** We expose the limitation of one-sided `T0`-only optical flow (`farneback`, `raft`), introduce bidirectional consistency-weighted variants (`farneback_bi` tuned on train days only, `raft_bi`), and fine-tune Practical-RIFE v4.25 (`rife_astra`) on fixed `[170, 340] K` normalization.
- **Pre-Registered Ablation & Failure Analysis:** We evaluate a pre-registered gradient-loss variant (`v2a`/`v2b`), document it honestly as a negative result (`ml/runs/v2_RESULT.md`), analyze worst-case vs. typical test failures, and deploy an end-to-end FastAPI + React/TypeScript Studio enforcing `OBSERVED` vs. `RECONSTRUCTED` badging and Kelvin-unit provenance.

---

## 2. Related Work

### 2.1 Geostationary Infrared Cloud & Convection Monitoring
Schmit et al. [1] and NOAA GOES-R documentation [2] detail the 16-band ABI sensor, where Band 13 (`10.35 µm`, `2 km` nadir nominal resolution) serves as the clean longwave infrared window minimally affected by water vapor absorption. Mecikalski & Bedka [3] and Bedka et al. [4] established infrared brightness-temperature gradients and cloud-top cooling rates (`< 235 K` convective cores / overshooting tops) as key indicators of convective initiation and severe weather.

### 2.2 Classical and Deep Optical Flow
Variational optical flow began with Horn & Schunck [5] (global smoothness + brightness constancy) and Lucas & Kanade [6] (local gradient registration). Farnebäck [7] introduced dense polynomial-expansion motion estimation in a multi-scale Gaussian pyramid (`cv2.calcOpticalFlowFarneback`). Deep optical flow progressed from FlowNet [8] and FlowNet 2.0 [9] to PWC-Net [10] (pyramid, warping, cost volume) and RAFT [11], which computes an all-pairs 4D correlation volume refined iteratively via a convolutional GRU.

### 2.3 Video Frame Interpolation (VFI)
Modern VFI spans spatially adaptive separable kernels (SepConv [12]), bidirectional flow + occlusion reasoning (Super SloMo [13], DAIN [14]), differentiable forward splatting (Softmax Splatting [15]), and real-time intermediate flow estimation: RIFE [16] directly predicts intermediate flows `F_{t->0}, F_{t->1}` and fusion masks via IFNet for arbitrary `t in (0, 1)`, followed by IFRNet [17], Transformer-based VFIformer [18], and all-pairs multi-field AMT [19].

### 2.4 Spatiotemporal Weather Prediction
Deep learning has transformed short-range nowcasting and medium-range weather prediction, from ConvLSTM [20] and U-Net-based RainNet [21] to generative radar nowcasting (DGMR [22]), large-context MetNet-2 [23], physics-conditioned NowcastNet [24], and global 3D/graph models Pangu-Weather [25] and GraphCast [26]. Unlike multi-hour autoregressive forecasting, ASTRA focuses specifically on **bounded two-endpoint temporal reconstruction** (`T0` and `T1` observed) in native satellite Kelvin.

---

## 3. Dataset & Evaluation Protocol

- **Source:** NOAA GOES-16 `ABI-L2-CMIPF` Channel 13 (`10.35 µm`), fetched anonymously from public AWS S3 (`noaa-goes16`).
- **Curated Archive:** `45` days (`89` hourly scenes, `534` full-disk `5424 × 5424` scans), encoded as `uint16 = round((K - 150) * 100)`. Invalid pixels (`encoded == 0`, clipped-low `encoded == 1`, or sensor-max `K >= 341.0`) are masked `NaN`.
- **Quality Indexing:** `data/quality/scan_quality.json` classifies `519` scans `ok`, `8` `ok_masked`, `0` `bad_pixels`, and `7` `dropout`. Dropout/bad-pixel scans are excluded from evaluation.
- **Strict Date Split (`seed = 42`):**
  - **Train:** `31` days (`31` scenes, `3,897` `384 × 384` cached crop locations in `ml/cache/train`).
  - **Validation:** `7` days (`7` scenes, `64` fixed `256 × 256` samples for training monitor + `112` paired `512 × 512` samples across `20/30/60` min gaps).
  - **Held-Out Test:** `7` days (`2024-01-15`, `2024-01-25`, `2024-03-25`, `2024-05-15`, `2024-12-05`, `2025-01-05`, `2025-03-25`) — zero overlap with train or validation days (`112` paired `512 × 512` samples per method = `784` total evaluations across `7` methods).

---

## 4. Methodology

### 4.1 Evaluated Methods
Every method implements `reconstruct(f0, f1, t)` taking `float32` Kelvin arrays `(H, W)` and `t in (0, 1)`:
1. **`linear` (baseline):** `(1 - t) * f0 + t * f1`.
2. **`farneback` (one-sided classical):** Default Farneback parameters (`levels=3, winsize=15, poly_n=5, iterations=3`) on jointly normalized 8-bit view, warping `T0` forward only (`warp_frame_forward(f0, F01, t)`).
3. **`farneback_bi` (bidirectional classical, TRAIN-tuned):** Computes both `F01` and `F10` with parameters tuned solely on `24` TRAIN-split crops (`levels=4, winsize=21, poly_n=5, poly_sigma=1.2, iterations=5`; `2.017 K` train RMSE vs. `2.074 K` default). Warps both `T0` (`t * F01`) and `T1` (`(1 - t) * F10`), computes forward-backward consistency error `fb_err = ||F01(x) + F10(x + F01(x))||_2`, sets `alpha = exp(-fb_err / 4.0)`, and blends `alpha * ((1 - t)*w0 + t*w1) + (1 - alpha) * linear`.
4. **`raft` (one-sided pretrained):** `torchvision` `raft_small` (`Raft_Small_Weights.DEFAULT`), warping `T0` only.
5. **`raft_bi` (bidirectional pretrained):** Computes `F01` and `F10` with `raft_small` and applies the same consistency-weighted bidirectional blend as `farneback_bi`.
6. **`rife` (pretrained VFI):** Practical-RIFE v4.25 (`flownet.pkl`, MIT License) applied in `fp32` to fixed `[170.0, 340.0] K` normalized inputs padded to a multiple of `64`.
7. **`rife_astra` (fine-tuned VFI, `v1`):** Student-only IFNet fine-tuning initialized from pretrained Practical-RIFE v4.25 (`flownet.pkl`):
   - **Data & Augmentation:** Random `256 × 256` sub-crops from `384 × 384` cache blocks, random flips/rotations, temporal reversal (`t -> 1 - t`), `20–60` min gaps.
   - **Optimization:** AdamW [30] (`lr = 2.0e-5`, `weight_decay = 1.0e-4`), linear warmup (`200` steps) + cosine decay [29] (`min floor 0.05×`), `batch_size = 8` × `grad_accum_steps = 2` (`16` effective), `bfloat16` autocast, `20,000` steps (`51 min 15 s`, `0.854 h`, `0.91 GB` peak VRAM on RTX 5060).
   - **Loss:** `1.0 * L1 + 0.5 * Lap (3-level Laplacian pyramid L1) + 0.1 * (1 - SSIM)` [28]. Best checkpoint selected at **step `13000`** (`val/rmse_k = 2.866 K`).

### 4.2 Metrics & Uncertainty
All metrics are computed in **Kelvin (K)** on valid overlapping pixels over the fixed `170.0 K` (`170–340 K`) range:
- **MSE (`K²`)**, **RMSE (`K`)**, **MAE (`K`)**, **PSNR (`dB`, `170 K` span)**, **SSIM (`170 K` span)** [28].
- **Cold-Pixel RMSE (`K`):** RMSE restricted to convective cloud tops where `GT < 235.0 K`.
- **Sharpness Ratio:** `mean(||∇pred||) / mean(||∇gt||)` (`1.0` = identical gradient magnitude).
- **Laplacian-Variance Ratio:** `var(Laplacian(pred)) / var(Laplacian(gt))` (held out from all training losses).
- **Heuristic Spatial Confidence & Correlation:** Bidirectional warp consistency `exp(-|w0(t) - w1(1-t)| / 10 K)`, evaluated via Spearman rank correlation [32] against true absolute error.
- **Paired Day-Bootstrap Confidence Intervals:** `1,000`-resample nonparametric bootstrap [31] over **unique days** (`7` test days), clustering all samples per day.

---

## 5. Results & Visual Evidence

### 5.1 Final Held-Out Test Performance (`ml/results/final/results.json`)

> **`±` denotes standard deviation (`std`) across samples (`N = 14`, `28`, `70` for `20`, `30`, `60` min gaps).**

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

### 5.2 Paired Day-Bootstrap Comparisons (`TEST`, `n = 112` pairs across `7` days)

| Comparison (`A` vs `B`) | Mean ΔRMSE (K) | 95% Day-Bootstrap CI (K) | Win Fraction (`A < B`) |
|---|---:|---:|---:|
| `rife_astra` vs `rife` | **-0.474** | `[-0.558, -0.409]` | **1.000** |
| `rife_astra` vs `farneback_bi` | **-0.503** | `[-0.663, -0.370]` | **0.991** |
| `rife` vs `linear` | **-1.194** | `[-1.539, -0.899]` | **1.000** |

### 5.3 Paper Figures (Generated From Real Saved Logs & Test JSON)

1. **Test RMSE & Cold-Pixel RMSE by Gap:** [`fig1_rmse_cold_by_gap.png`](file:///d:/EDI/astra-backend/ml/results/paper_figs/fig1_rmse_cold_by_gap.png)
2. **Training & Validation Trajectory (`rife_astra`):** [`fig2_training_val_curve.png`](file:///d:/EDI/astra-backend/ml/results/paper_figs/fig2_training_val_curve.png)
3. **Paired Day-Bootstrap 95% CI Forest Plot:** [`fig3_paired_bootstrap_ci.png`](file:///d:/EDI/astra-backend/ml/results/paper_figs/fig3_paired_bootstrap_ci.png)
4. **Error vs. Motion Bin (`512 × 512` Test):** [`error_vs_motion_bin_final.png`](file:///d:/EDI/astra-backend/ml/results/final/error_vs_motion_bin_final.png)
5. **Heuristic Confidence vs. Error Scatter:** [`confidence_vs_error_scatter_final.png`](file:///d:/EDI/astra-backend/ml/results/final/confidence_vs_error_scatter_final.png)
6. **Failure & Typical Gallery (`12` Test Strips):** [`ml/results/gallery/`](file:///d:/EDI/astra-backend/ml/results/gallery/) (worst case `4.211 K` at `60_min`; median/typical `2.309–2.408 K`).

### 5.4 Pre-Registered Gradient-Loss Ablation (`v2` Negative Result)
To test whether an explicit Sobel gradient loss (`L_grad`) could raise `rife_astra`'s sharpness ratio (`0.74–0.81`) closer to `1.0`, we pre-registered a 6-part selection rule (`ml/runs/v2_selection_rule.md`) and trained `v2a` (`w = 0.074681`, `0.5× L1`) and `v2b` (`w = 0.224051`, `1.5× L1`) from pretrained RIFE weights. Neither candidate passed criteria **c** (`+0.05` sharpness) or **d** (`LapVarRatio > v1`): `v2a` and `v2b` differed from `v1` by `+0.007 K` RMSE and `<= 0.00017` `L_grad` across `112` VAL samples. Both candidates were archived (`status="archived"`) and `v1` (`rife_astra`) was retained.

---

## 6. System Implementation

- **Backend (`FastAPI` + `PyTorch` [33] + `NumPy` [34] + `SciPy` [35] + `scikit-image` [36] + `OpenCV` [37] + `Matplotlib` [38]):** Serves `/health`, `/methods`, `/scenes`, `/demo-scenes`, `/scenes/{id}/preview`, `/region`, `/reconstruct`, `/export` (`gif`/`png`/`json`), and `/results`, with `ASTRA_CORS_ORIGINS` and `ASTRA_DEVICE` (`cuda`/`cpu`) configuration.
- **Frontend (`React 19` + `TypeScript` + `Vite` + `TanStack Query`):** Strictly live-wired (`"Backend offline"` state when unreachable), enforces `OBSERVED` vs. `RECONSTRUCTED` badges on every image, displays Kelvin units and native crop dimensions, and supports interactive `256–1024 px` crop selection, 4 viewer modes (`single`, `side`, `swipe`, `flicker`), and multi-method diagnostics.

---

## 7. Limitations

- **Single satellite & single band:** Only GOES-16 ABI Band 13 (`10.35 µm`) is evaluated; multi-band water vapor or cross-satellite transfer is untested.
- **Temporal & spatial scope:** `45` days total, `512 × 512` crops, and `20–60` minute gaps.
- **Smoothing trade-off:** While `rife_astra` achieves the lowest Kelvin RMSE and cold-pixel RMSE, its predictions are smoother than raw satellite imagery (`SharpRatio = 0.741–0.814`, `LapVarRatio = 0.330–0.391`).

---

## References

[1] Schmit, T. J., Griffith, P., Gunshor, M. M., Daniels, J. M., Goodman, S. J., & Lebair, W. J. (2017). A Closer Look at the ABI on the GOES-R Series. *Bulletin of the American Meteorological Society*, 98(4), 681–698. https://doi.org/10.1175/BAMS-D-15-00230.1  
[2] NOAA National Environmental Satellite, Data, and Information Service (NESDIS). GOES-R Series Advanced Baseline Imager (ABI) Level 2 Cloud and Moisture Imagery Product (ABI-L2-CMIPF). Public AWS Registry (`noaa-goes16`).  
[3] Mecikalski, J. R., & Bedka, K. M. (2006). Forecasting Convective Initiation by Monitoring the Evolution of Moving Cumulus in Daytime GOES Imagery. *Monthly Weather Review*, 134(1), 49–78.  
[4] Bedka, K. M., Brunner, J., Dworak, R., Feltz, W., Otkin, J., & Greenwald, T. (2010). Objective Satellite-Based Detection of Overshooting Tops Using Infrared Window Channel Brightness Temperature Gradients. *Journal of Applied Meteorology and Climatology*, 49(2), 181–202.  
[5] Horn, B. K. P., & Schunck, B. G. (1981). Determining Optical Flow. *Artificial Intelligence*, 17(1–3), 185–203.  
[6] Lucas, B. D., & Kanade, T. (1981). An Iterative Image Registration Technique with an Application to Stereo Vision. *Proceedings of IJCAI*, 674–679.  
[7] Farnebäck, G. (2003). Two-Frame Motion Estimation Based on Polynomial Expansion. *Scandinavian Conference on Image Analysis (SCIA)*, LNCS 2749, 363–370.  
[8] Dosovitskiy, A., Fischer, P., Ilg, E., Häusser, P., Hazirbas, C., Golkov, V., van der Smagt, P., Cremers, D., & Brox, T. (2015). FlowNet: Learning Optical Flow with Convolutional Networks. *Proceedings of IEEE ICCV*, 2758–2766.  
[9] Ilg, E., Mayer, N., Saikia, T., Keuper, M., Dosovitskiy, A., & Brox, T. (2017). FlowNet 2.0: Evolution of Optical Flow Estimation with Deep Networks. *Proceedings of IEEE CVPR*, 2462–2470.  
[10] Sun, D., Yang, X., Liu, M.-Y., & Kautz, J. (2018). PWC-Net: CNNs for Optical Flow Using Pyramid, Warping, and Cost Volume. *Proceedings of IEEE/CVF CVPR*, 8934–8943.  
[11] Teed, Z., & Deng, J. (2020). RAFT: Recurrent All-Pairs Field Transforms for Optical Flow. *Proceedings of ECCV*, 402–419.  
[12] Niklaus, S., Mai, L., & Liu, F. (2017). Video Frame Interpolation via Adaptive Separable Convolution. *Proceedings of IEEE ICCV*, 261–270.  
[13] Jiang, H., Sun, D., Jampani, V., Yang, M.-H., Learned-Miller, E., & Kautz, J. (2018). Super SloMo: High Quality Estimation of Multiple Intermediate Frames for Video Interpolation. *Proceedings of IEEE/CVF CVPR*, 9000–9008.  
[14] Bao, W., Lai, W.-S., Ma, C., Zhang, X., Gao, Z., & Yang, M.-H. (2019). Depth-Aware Video Frame Interpolation. *Proceedings of IEEE/CVF CVPR*, 3703–3712.  
[15] Niklaus, S., & Liu, F. (2020). Softmax Splatting for Video Frame Interpolation. *Proceedings of IEEE/CVF CVPR*, 5437–5446.  
[16] Huang, Z., Zhang, T., Heng, W., Shi, B., & Zhou, S. (2022). Real-Time Intermediate Flow Estimation for Video Frame Interpolation (RIFE). *Proceedings of ECCV*, 624–642.  
[17] Kong, L., Jiang, B., Luo, D., Chu, W., Huang, X., Tai, Y., Wang, C., & Yang, J. (2022). IFRNet: Intermediate Feature Refine Network for Efficient Frame Interpolation. *Proceedings of IEEE/CVF CVPR*, 1969–1978.  
[18] Lu, L., Wu, R., Lin, H., Lu, J., & Jia, J. (2022). Video Frame Interpolation with Transformer (VFIformer). *Proceedings of IEEE/CVF CVPR*, 3532–3542.  
[19] Li, Z., Zhu, Z.-L., Han, L.-H., Hou, Q., Guo, C.-L., & Cheng, M.-M. (2023). AMT: All-Pairs Multi-Field Transforms for Efficient Frame Interpolation. *Proceedings of IEEE/CVF CVPR*, 9801–9810.  
[20] Shi, X., Chen, Z., Wang, H., Yeung, D.-Y., Wong, W.-K., & Woo, W.-C. (2015). Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting. *Advances in Neural Information Processing Systems (NeurIPS)*, 28, 802–810.  
[21] Ayzel, G., Scheffer, T., & Heistermann, M. (2020). RainNet v1.0: a convolutional neural network for radar-based precipitation nowcasting. *Geoscientific Model Development*, 13(6), 2631–2644.  
[22] Ravuri, S., Lenc, K., Willson, M., Kangin, D., Lam, R., Mirowski, P., et al. (2021). Skilful precipitation nowcasting using deep generative models of radar. *Nature*, 597, 672–677.  
[23] Espeholt, L., Agrawal, S., Sønderby, C. K., Kumar, M., Heek, J., Bromberg, C., et al. (2022). Deep learning for twelve hour precipitation forecasts. *Nature Communications*, 13, 5145.  
[24] Zhang, Y., Long, M., Chen, K., Xing, L., Jin, R., Jordan, M. I., & Wang, J. (2023). Skilful nowcasting of extreme precipitation with NowcastNet. *Nature*, 619, 526–532.  
[25] Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X., & Tian, Q. (2023). Accurate medium-range global weather forecasting with 3D neural networks. *Nature*, 619, 533–538.  
[26] Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., et al. (2023). Learning skillful medium-range global weather forecasting. *Science*, 382(6677), 1416–1421.  
[27] Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*, LNCS 9351, 234–241.  
[28] Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612. https://doi.org/10.1109/TIP.2003.819861  
[29] Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *International Conference on Learning Representations (ICLR)*.  
[30] Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). *International Conference on Learning Representations (ICLR)*.  
[31] Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. *The Annals of Statistics*, 7(1), 1–26.  
[32] Spearman, C. (1904). The Proof and Measurement of Association between Two Things. *The American Journal of Psychology*, 15(1), 72–101.  
[33] Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 8024–8035.  
[34] Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2  
[35] Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2  
[36] van der Walt, S., Schönberger, J. L., Nunez-Iglesias, J., Boulogne, F., Warner, J. D., Yager, N., et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453. https://doi.org/10.7717/peerj.453  
[37] Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*, 25(11), 120–123.  
[38] Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95.
