# ASTRA — Project Context Brief (for the coding agent)

Read this fully before doing anything. If the code contradicts anything here, tell me about the conflict instead of silently following either one. Items marked (verify) came from earlier agent reports and must be checked against the actual code.

---

## 1. What the project is

ASTRA = Atmospheric State Temporal Reconstruction using AI. Given two real geostationary satellite scans (T0, T1) it reconstructs an intermediate frame at a time t between them, then checks it against a real withheld scan (ground truth) when one exists.

- Data: NOAA GOES-16, ABI product ABI-L2-CMIPF, Channel 13 (10.35 um clean-window thermal infrared), public AWS bucket `noaa-goes16`, anonymous access, no account needed.
- Validation idea: take three real consecutive scans (T0, T-mid, T1), hide T-mid, reconstruct it from T0 and T1, compare against the real T-mid.
- This is a university project (Engineering Design and Innovation). Current goal: a demo-ready backend, then a trained model, then a new frontend. The user is not currently aiming for a paper.

## 2. Machine and environment

- Windows. Backend: `D:\EDI\astra-backend` (single live copy; this is the workspace root and has the `.venv`). Older backend copies at `D:\ASTRA\astra-project\astra-backend` and `E:\SEM 3\ASTRA\astra-project` are backups: do not edit them.
- Frontend template (separate; do not work on it now): cloned from https://github.com/vedantjaiswal13/EDI- into `D:\EDI\ASTRA-`.
- GPU: NVIDIA RTX 5060 (Blackwell). PyTorch needs a CUDA 12.8 or newer build. RIFE's repo requires Python 3.11 or older.
- Backend stack: Python, FastAPI, uvicorn, NumPy, OpenCV, scikit-image, h5py, PyTorch/torchvision (RAFT).
- A Dataset v2 download may be running in a separate terminal (writes `data/raw/download.log` and `data/raw/manifest.json`). Never modify, move, or delete anything under `data/raw`, never start downloads, and read manifest.json defensively (it can be rewritten while you read it).

## 3. What exists today (verified by a read-only audit)

- Ingestion: `app/data/goes16_fetch.py` uses anonymous HTTPS requests and h5py (not s3fs/xarray/netCDF4). Dataset v2 = Kelvin stored as uint16 = round((K-150)*100) in compressed .npz + metadata JSON, 45 days x 2 CONSECUTIVE hours (so 60-minute intervals are possible), `data/raw/manifest.json` with relative paths.
- New modules (done, tested): `app/data/dataset_v2.py` (defensive manifest reader, Kelvin decode with validity mask, scene listing with true t for ground-truth scans, native-resolution `crop_region` with 128-1024 px limits, legacy triplet loader, display PNG at the response edge only) and `app/processing/methods.py` (`reconstruct(f0, f1, t)` interface, registry, `GET /methods`).
- Legacy data (old pipeline, 8-bit): `sample_data/triplets/` has 51 triplet folders of 8-bit arrays, each scan normalized by ITS OWN full-disk min/max to 0-255 (those per-scan values were not saved; original Kelvin is not recoverable). T0/mid/T1 are 10 minutes apart. Its `manifest.json` is STALE (lists only 2).
- `sample_data/patches/`: 408 patches on disk (train: 40 triplets = 320 patches; val: 11 triplets = 88 patches). `patches_manifest.json` is STALE (lists only 16 patches from 2 triplets). Count files, do not trust these manifests.
- Refinement model (`PatchRefinementUNet`), verified from its checkpoint: epoch 12 of 18, val_loss 0.04329, triplets_count 50, total_patches 400, loss = 0.8*L1 + 0.2*(1-SSIM) (NOT 0.85/0.15). Trained on legacy 8-bit patches. Checkpoint `checkpoints/best_refinement_model.pth`; loss curve `checkpoints/loss_curve.png`.
- Direct synthesis model (`DirectSynthesisUNet`): checkpoint epoch 8, best_val_loss 0.0888, val_l1 0.0498 (a different composite loss including a Sobel edge term, so not comparable to the refinement loss). No dataset size, config, or training log is stored. Script defaults suggest max_train=128, max_val=32 patches (verify). Trained on legacy 8-bit patches with Farneback-flow channels. It was never evaluated against the baselines at scale.
- Both legacy models were trained on per-scan-normalized 8-bit data. The normalization constants are not stored, so they cannot be applied faithfully to Kelvin crops. The wrapper's crop-level min/max stretch is a guess and does NOT reproduce the old outputs (mean abs diff 0.50 and 2.73 on a 0-255 scale; max 11.6 and 16.4). STATUS: legacy; excluded from the Kelvin pipeline until retrained on Kelvin data.
- Other methods in the registry: linear (baseline), farneback (classical), raft (pretrained `raft_small`; downscales internally only when max(H, W) > 1024, and reports it), rife (planned).
- API in `routes.py` (legacy-era, still present): `GET /health`, `/triplets`, `/sample-pair`, `POST /generate`, plus `/benchmark`, `/neural-synthesis/samples`, thumbnails, sequence, and live-GOES routes. `/generate` caching only applies when preview_size >= 5424 and t = 0.5.
- The old React dashboard is gone from this workspace; the new frontend will be built later from the template.

## 4. Measured results so far (legacy 8-bit normalized units, NOT Kelvin)

Both tables below come from ONE triplet (2024-01-01_18, mid-scan 18:10) and must be described that way. The checkpoint's validation set was also used for early stopping and checkpoint selection, so it is not a clean test set.

Patch-level benchmark (`benchmark_summary.json`): 8 validation patches, all from triplet 2024-01-01_18 (NOT 80 patches):

| Method | MSE | PSNR (dB) | SSIM | MAE |
|---|---|---|---|---|
| Linear | 125.50 | 27.78 | 0.7201 | 6.81 |
| Farneback | 79.90 | 29.78 | 0.8365 | 5.54 |
| RAFT | 104.59 | 28.62 | 0.8081 | 6.18 |
| RAFT + Refinement | 115.01 | 28.09 | 0.8027 | 7.21 |

Full-frame result (5424x5424, same triplet, from earlier terminal runs; no saved output file records it, so re-run before citing): Linear MSE 36.35 / PSNR 32.53 / SSIM 0.8924 / MAE 2.51; Farneback 18.61 / 35.43 / 0.9465 / 2.06; RAFT 47.96 / 31.32 / 0.8917 / 3.02; RAFT + Refinement (tiled) 156.90 / 26.17 / 0.6772 / 8.83.

Interpretation so far: Farneback wins on small motion between 10-minute scans; RAFT was downscaled about 5.3x at full frame (on 512x512 crops it runs natively, so its ranking may change); the refinement model did not beat the baselines. All of this must be re-measured on Kelvin data with a date-based split.

## 5. Known problems and lessons (do not repeat these)

1. A previous UI generator invented fake model names, GPU stats, storms, and metric numbers. All numbers and images must come from real computation.
2. A hidden `preview_size=1024` downsampling made benchmark metrics look far better (Linear MSE 0.94 vs 36.35 at full res). Never change resolution, units, ground truth, or split without telling me.
3. Metrics are currently computed on 0-255 normalized values, not Kelvin. This is being fixed with Dataset v2.
4. The current split is by patch/triplet within the same dates. The new evaluation must split by date.
5. Evaluating a patch-trained model with a different (tiled, full-frame) inference path creates a train/test mismatch. Train and infer at matching scale.
6. Do not let two copies of the project (D: and E:) drift apart.
7. The legacy refinement and direct-synthesis models cannot be applied to Kelvin data with a guessed normalization. Do not silently run them on Kelvin crops. Return a clear "not available for Kelvin data" response, or run them only on the legacy data path.
8. `patches_manifest.json` and `sample_data/triplets/manifest.json` are stale. Count the files on disk.
9. Do not cite numbers that no saved file records. Re-run and save outputs.
10. New models must use a FIXED normalization (180-320 K mapped to 0-1), never per-crop or per-scan min/max, and the constants must be stored in the checkpoint.

## 6. The plan (milestones)

STATUS: B1 (download) running in a separate terminal; B3.1 and B3.2 done and tested; next is B3.3-B3.5 (region, sequences, Kelvin metrics, confidence/residual). Legacy models are marked legacy; a new Kelvin-trained model comes in B6.

- B0: backup, git hygiene, GPU check.
- B1: Dataset v2: all scans per chosen hour, 40+ days across seasons, stored as Kelvin uint16 = round((K-150)*100), manifest, resumable, disk estimate first (stop and ask above 150 GB).
- B2: audit of existing backend (read-only report).
- B3: API v2: data layer (float32 Kelvin, native-resolution region crops), method interface `reconstruct(f0, f1, t)` + registry + `GET /methods`, `POST /region`, `POST /reconstruct` with arbitrary t values, Kelvin metrics, confidence + residual maps, export (gif/png/json), pytest.
- B4: demo-readiness: cached real demo scenes, `scripts/demo_cli.py`, `/health`, one-command start, no internet needed at demo time. = Milestone A.
- B5: evaluation harness: date-based train/val/test splits, 512x512 native-resolution crops, intervals of 20/30/60 min using real intermediate scans as ground truth, results binned by motion size, confidence-vs-error Spearman correlation.
- B6: fine-tune pretrained RIFE (Practical-RIFE, MIT license) on the RTX 5060; pretrained RIFE evaluated as a baseline first; fallback is a flow-conditioned residual U-Net. = Milestone B.
- B7: register the model, serve `/results`, rerun demo cache, README.
- Then: a new frontend (separate repo).

## 7. Non-negotiable rules

1. No fabricated, hardcoded, or simulated numbers or images. If something is unavailable, return null with a reason.
2. Every response states whether a frame is OBSERVED or RECONSTRUCTED.
3. Metrics are in Kelvin at native resolution on the stated region. Any other resolution or unit must be labeled in the response.
4. Never change evaluation methodology silently. Tell me before changing resolution, units, ground truth, or split.
5. After each change, say exactly what you ran to test it and what the output was.
6. Keep working code. Do not rewrite what already works. Do not delete the old data or checkpoints.
7. Work in small steps. After each step, stop and let me check before the next one.
8. Do not invent file contents, results, or APIs you have not read. If you are unsure, read the code or ask.
