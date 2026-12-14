# ASTRA Backend (`astra-backend`)

**ASTRA (Atmospheric State Temporal Reconstruction using AI)** reconstructs intermediate geostationary infrared satellite frames between two real NOAA GOES-16 scans (`T0`, `T1`) at arbitrary normalized time `t in [0, 1]` in native **Kelvin (`float32`)**, and validates against withheld observed intermediate scans.

---

## Setup

- **OS / Python:** Windows, Python `<= 3.11` (tested on Python 3.11.9).
- **GPU (RTX 5060 / Blackwell):** Install PyTorch with CUDA 12.8+:
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
- **Dependencies:**
  ```powershell
  pip install -r requirements.txt
  pip install h5py pyyaml tensorboard "setuptools<81" gdown pytest
  ```
- **Device selection:** Set `ASTRA_DEVICE=cuda` (default) or `ASTRA_DEVICE=cpu`.

---

## Data Source (NOAA GOES-16 on AWS)

- **Product:** NOAA GOES-16 `ABI-L2-CMIPF`, Channel 13 (`10.35 µm` clean-window thermal IR), anonymous HTTPS access from public AWS S3 bucket `https://noaa-goes16.s3.amazonaws.com` (parsed via `h5py`, no AWS account required).
- **Dataset v2 (`data/raw/`):** 45 distinct days across 2024–early 2025, 2 consecutive UTC hours per day (`89` hours / `534` scans; `2024-02-15_13` unavailable on server). Stored as compressed `.npz` (`uint16 = round((K - 150) * 100)`, `0` = invalid/space) with relative-path `data/raw/manifest.json`.
- **Quality masking (`data/quality/scan_quality.json`):** Marks `v == 0`, `v == 1` (clipped-low), and `K >= 341.0` (`v >= 19100`, sensor max) as invalid; flags `"dropout"` (`valid_fraction < 0.78`) and `"bad_pixels"` (`bad_fraction > 0.001`).

Download & repair Dataset v2:
```powershell
python -m app.data.goes16_fetch --estimate-only
python -m app.data.goes16_fetch --v2
python -m app.data.goes16_fetch --repair
```

---

## Reproducing Training & Evaluation

1. **Build date-based splits (70/15/15: 31 train / 7 val / 7 test days):**
   ```powershell
   python ml/build_splits.py --seed 42
   ```

2. **Build `uint16` memmap crop caches (train and val only, `384×384`):**
   ```powershell
   python ml/train/build_crops.py --split train --n-crops 150
   python ml/train/build_crops.py --split val --n-crops 150
   ```

3. **Fine-tune Practical-RIFE v4.25 (`rife_astra`, student-only, `bf16`):**
   ```powershell
   python ml/train/finetune_rife.py --config ml/configs/rife_ft.yaml --hours 6
   # Resume if interrupted:
   python ml/train/finetune_rife.py --config ml/configs/rife_ft.yaml --hours 6 --resume
   # Monitor with TensorBoard:
   tensorboard --logdir ml/runs
   ```

4. **Evaluate registered methods on `val` (Kelvin, 512×512 native crops, `170 K` range):**
   ```powershell
   python ml/evaluate.py --split val --crops-per-scene 2 --seed 42
   ```

---

## Running the API & Offline Demo

- **Start server (offline):**
  ```powershell
  .\run.bat
  ```
  Swagger UI: `http://127.0.0.1:8000/docs` | Health: `http://127.0.0.1:8000/health`
- **Precompute demo cache (`calm`, `fast`, `hard`) & run CLI demo:**
  ```powershell
  python scripts/prepare_demo.py
  python scripts/demo_cli.py
  ```
- **Run API v2 tests:**
  ```powershell
  python -m pytest tests/test_api_v2.py -v
  ```

### Key API v2 Endpoints
- `GET /health`, `GET /methods`, `GET /scenes`, `GET /scenes/{id}/preview`
- `POST /region`, `POST /reconstruct`, `POST /export` (`gif` | `png` | `json`)

---

## Credits & Licenses
- **Practical-RIFE (v4.25):** [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE), vendored under `ml/third_party/rife/` with its **MIT License** ([LICENSE](ml/third_party/rife/LICENSE)).
- **RAFT (`raft_small`):** Pretrained optical flow from `torchvision.models.optical_flow` (`Raft_Small_Weights.DEFAULT`).
- **Satellite Data:** NOAA GOES-16 ABI-L2-CMIPF public dataset on AWS (`noaa-goes16`).
