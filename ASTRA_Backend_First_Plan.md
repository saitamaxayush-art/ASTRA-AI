# ASTRA — Backend-First Plan (Demo-Ready, Then Trained Model, Then Frontend)

**Order of work:** backend and data first, so the frontend later has a stable, real API to talk to. Two milestones:

- **Milestone A (demo-ready backend, ~Day 4):** real data, region crops, in-between frame sequences with four methods, Kelvin metrics, tests, offline-safe demo scenes. Fully usable from the API docs page and a CLI script, no frontend needed.
- **Milestone B (trained model, ~Day 8):** a fine-tuned model trained on your RTX 5060, evaluated on a date-based test split, and registered in the API.

Then the frontend (Studio) is built on top of the finished API.

---

## Paste at the top of EVERY Antigravity session

```
Project rules (non-negotiable):
1. No fabricated, hardcoded, or simulated numbers or images. Everything
   returned by the API comes from a real computation or a real file. If
   something is unavailable, return null with a reason, never a stand-in.
2. Every response says whether a frame is OBSERVED or RECONSTRUCTED.
3. Metrics are in brightness temperature (Kelvin) at native resolution on
   the stated region. Any other resolution or unit must be labeled in the
   response.
4. Never change evaluation methodology silently. Tell me before changing
   resolution, units, ground truth, or split.
5. After each change, tell me exactly what you ran to test it and what the
   output was. "Should work" is not a test.
6. Keep working code. Don't rewrite what already works.
```

---

## Day map

| Phase | Days | What |
|---|---|---|
| B0 | 1 | Backup, repo hygiene, GPU check |
| B1 | 1 (runs in background) | Dataset v2 download, Kelvin storage |
| B2 | 1 | Audit of the existing backend |
| B3 | 2–4 | API v2 (data layer, method interface, region, sequences, metrics, confidence, export, tests) |
| B4 | 4 | Demo-readiness: cached demo scenes, run script, health checks → **Milestone A** |
| B5 | 4–6 | Evaluation harness (date split, Kelvin, motion bins, baselines) |
| B6 | 5–8 | Train the model on the 5060 → **Milestone B** |
| B7 | 8–9 | Register the model, final backend hardening |
| F | after | Frontend Studio on the finished API |

B5 and B6 overlap: the harness is what training is judged by, so build it before the long training run.

---

# B0 — Safety and setup (Day 1, ~1 hour)

**Do manually:**
1. Copy the current project to `astra-v1-backup/`. Never edit it.
2. `git init` in the backend (or use your repo). `.gitignore`: `sample_data/`, `data/`, `checkpoints/`, `.venv/`, `__pycache__/`.
3. `nvidia-smi` — note the VRAM (RTX 5060 is likely 8 GB).
4. RTX 50-series (Blackwell) needs a PyTorch build with **CUDA 12.8 or newer**; older builds fail with "no kernel image". Install from the pytorch.org selector. RIFE's repo asks for **Python 3.11 or older**, so make the ML environment Python 3.11.
5. Verify:
   ```
   python -c "import torch; print(torch.__version__, torch.cuda.is_available()); x=torch.randn(1000,1000,device='cuda'); print((x@x).sum())"
   ```

**Done when:** the backup exists, the server still starts, and the CUDA op runs.

---

# B1 — Dataset v2 download (start Day 1, runs in the background)

Your current arrays were normalized to 0–255, so the original Kelvin values can't be recovered. This download fixes that and gives you more data.

**Prompt:**
```
Extend the GOES-16 ingestion script to build Dataset v2 in data/raw/:
1. Product ABI-L2-CMIPF Channel 13, anonymous S3 access, as before.
2. At least 40 distinct days across different months/seasons of 2024 and
   early 2025, with hours spread across the day (day and night).
3. For each chosen hour, download ALL scans in that hour (full-disk scans
   arrive about every 10 minutes), keeping each scan's timestamp.
4. Store brightness temperature in KELVIN as uint16 =
   round((K - 150) * 100), compressed (npz), plus a small JSON with scan
   time and projection info. 8-bit PNG is for display only, never the
   source of truth.
5. Delete raw NetCDF after conversion. Skip and log failures; resume safely
   if interrupted. Write data/raw/manifest.json listing every scan.
6. Before downloading, estimate total disk usage and print it; stop and ask
   me if it would exceed 150 GB.
```
Let it run. Check `manifest.json` counts now and then.

**Done when:** the script is running and the first few days are in `data/raw/` with sane Kelvin values (cloud tops roughly 190–240 K, warm surface roughly 270–320 K).

---

# B2 — Audit (Day 1)

**Prompt:**
```
Audit the existing backend and give me a status report. Do not change
anything yet. For each item say: works / broken / missing, and how you
checked:
- ingestion (single + multi-triplet)
- Farneback, RAFT, linear, refinement U-Net (does the checkpoint load?)
- metrics module (what resolution and units does it use?)
- /triplets, /sample-pair, /generate (list request/response fields)
- caching, error handling, and any hardcoded paths or numbers
List the three riskiest problems for a live demo.
```

**Do manually:** paste the report to me before starting B3. Past reports from the tool have missed details (the resolution mismatch), so verify it.

---

# B3 — API v2 (Days 2–4)

Do these in order and test each before the next.

**Target API contract:**
```
GET  /health
GET  /methods                  -> name, description, kind (classical/pretrained/trained/baseline), status
GET  /scenes                   -> scenes with scan times and intervals
GET  /scenes/{id}/preview      -> downscaled full-disk preview (display only)
POST /region                   -> {scene_id, bbox} -> cropped T0/T1 (+ ground truth frames if they exist)
POST /reconstruct              -> {scene_id, bbox, methods[], t_values[]} -> frames, metrics, confidence, residual
POST /export                   -> gif | png | json (mp4 / NetCDF if time allows)
GET  /results                  -> evaluation outputs from ml/results (served from files, never recomputed per request)
```

### B3.1 Data layer
```
Add a data loader that reads scans as float32 Kelvin from the new uint16
format. Support the old npy triplets too, flagged "legacy: normalized units,
not Kelvin". Add a function to crop a native-resolution region by bbox
(validate bounds, min 128, max 1024 px per side). Display PNGs are produced
only at the response edge.
```
**Check:** crop 512x512, print min/max in Kelvin. Values should be physically plausible.

### B3.2 Method interface and registry
```
Refactor so every method implements reconstruct(f0, f1, t) -> frame for
float32 Kelvin inputs: linear, farneback, raft, raft_refined. Add a
registry; GET /methods returns name, description, kind, and status
(ready | training | planned). Adding a method should be one new file.
Methods must run at native resolution of the crop (no hidden resizing). If
RAFT needs resizing for memory, do it internally and report it in the
method's response metadata.
```
**Check:** `/methods` lists four methods with correct statuses.

### B3.3 Region and arbitrary t
```
Implement POST /region and POST /reconstruct. /reconstruct accepts
t_values like [0.25, 0.5, 0.75] and returns one frame per method per t.
Cache by (scene, bbox, method, t, model_version). Keep the core function
job-ready (pure function, no request objects) so it can move to a
background task later.
```
**Check:** request three t values; confirm three different frames per method.

### B3.4 Metrics in Kelvin
```
Compute MSE, MAE, PSNR, SSIM on the requested region against ground truth
when it exists (null with a reason otherwise). For PSNR use a stated data
range (e.g. 180-320 K) and put that range in the response. State units
and region size in every response. Legacy data is labeled "normalized
units".
```
**Check:** compare the API's numbers against a standalone script on the same crop.

### B3.5 Confidence and residual
```
Return the forward-backward flow consistency map labeled "heuristic", and
the absolute-error residual vs ground truth with its scale in Kelvin.
Include the Spearman correlation between confidence and error for the
region (null if no ground truth).
```
**Check:** the correlation is a real number; look at one residual image yourself.

### B3.6 Export and tests
```
Add POST /export for gif, png, and json. Write pytest tests for: unknown
scene id (404 with clear message), bbox out of bounds, missing ground truth
(nulls, no crash), t outside 0-1, unit and shape checks, cache hit returns
identical results. Show me the test output.
```
**Done when:** `pytest` passes.

---

# B4 — Demo-readiness → Milestone A (Day 4)

Make the backend reliable for a live demo, including when the network is bad.

**Prompt:**
```
1. Add a script scripts/prepare_demo.py that precomputes and caches real
   results for 3 chosen scenes (one slow-motion scene, one fast-motion
   scene, one hard case) for all ready methods. Cached results are real
   outputs of the real pipeline and must carry metadata: method, model
   version, bbox, timestamp computed. Label them "cached" in responses.
2. Add scripts/demo_cli.py that runs a full reconstruction for a scene and
   region and prints a metrics table, so the backend can be demoed
   without any frontend.
3. /health reports: data loaded, GPU available, checkpoint loaded, number
   of scenes, cache status.
4. Add a single command to start everything (run.bat) and a README section
   on setup.
5. Never require internet at demo time. All data and weights are local.
```

**Milestone A checklist (verify yourself):**
- [ ] `pytest` passes
- [ ] `/docs` page can run `/region` and `/reconstruct` for a user-chosen region
- [ ] Four methods return different, plausible frames with Kelvin metrics
- [ ] 3 cached demo scenes work with the network turned off
- [ ] `demo_cli.py` prints a real comparison table in under a minute
- [ ] Kill the server and restart with `run.bat`; everything comes back

---

# B5 — Evaluation harness (Days 4–6)

Decides whether your results mean anything. Build it before the long training run.

**Design:**
- **Split by date** (train/val/test are different days). Test days are never used during development.
- **Harder setting:** T0 and T1 farther apart (20, 30, 60 min), with the real 10-minute scans between as ground truth (gives multiple GT frames per pair).
- **Native-resolution crops** (512x512) from cloud-active regions, in Kelvin.
- **Bin by motion size** (mean Farneback displacement on the crop): small / medium / large.

**Prompt:**
```
In ml/, build the evaluation harness:
1. Build date-based splits from data/raw/manifest.json into
   ml/splits/{train,val,test}.json (about 70/15/15 of distinct days).
2. Sample evaluation crops (512x512, native resolution) from cloud-active
   regions using brightness-temperature variance; save crop coordinates so
   results are reproducible.
3. For each interval (20/30/60 min) build samples (T0, T1, [GT mids with
   their t]).
4. Run every registered method through reconstruct(f0, f1, t) and compute
   MSE, MAE, PSNR, SSIM in Kelvin per sample. Bin by motion magnitude.
   Save per-sample results to ml/results/*.json.
5. Confidence check: Spearman correlation between the forward-backward
   confidence and the actual per-pixel error, per method.
6. Save figures: error vs motion bin per method, confidence-vs-error scatter.
7. Fix random seeds; record package versions and git commit in every
   results file.
Print the mean +- std table per method per motion bin.
```

**Add pretrained RIFE as a baseline here** (setup in B6).

**Done when:** you have a table you trust, split by date, in Kelvin, binned by motion. What it shows is your real finding (for example, classical wins on small motion; a deep model may win on large motion).

---

# B6 — Train the model on the RTX 5060 → Milestone B (Days 5–8)

**Choice: fine-tune RIFE.** Practical-RIFE (MIT license, Huang et al., ECCV 2022) is small, supports arbitrary timesteps, and is pretrained on large video data. Fine-tuning it on your satellite data is far more likely to give a real improvement than training from scratch on a few hundred patches, which is what failed last time.

**Caveats:**
- Its weights are distributed via Google Drive links in the repo README: **download manually**, and check the repo's current recommended version.
- The repo says its training code is for reference only and not well organized. Budget a day to get fine-tuning running. Credit RIFE in your report.
- IR is single-channel: normalize 180–320 K to 0–1 and replicate to 3 channels.

**Fallback if RIFE fine-tuning isn't working by Day 7:** a flow-conditioned residual U-Net trained on Farneback-warped crops, trained and inferred at the same scale, with far more data than 320 patches.

**Hard stop:** on Day 8 freeze whatever you have and report it honestly, including if it doesn't beat the baselines.

**B6.1 Baseline first**
```
Add pretrained RIFE (MIT, Practical-RIFE) as a method behind the
reconstruct(f0, f1, t) interface. Handle 1-channel Kelvin input by
normalizing 180-320 K to 0-1 and replicating to 3 channels, then invert on
output. Pad inputs as RIFE requires. Run it through the B5 harness and report
results next to Linear/Farneback/RAFT.
```

**B6.2 Training pipeline**
```
In ml/train/, build a fine-tuning pipeline for RIFE:
1. Dataset: random 256x256 crops (384x384 if VRAM allows) from TRAIN-split
   days only, cloud-active only. Each sample: T0, T1, and a real GT middle
   scan at its true t. Augment with flips/rotations and temporal reversal.
2. Loss: L1 + Laplacian-pyramid loss (+ small SSIM term). Mixed precision,
   gradient accumulation if VRAM is tight. AdamW, cosine LR, low LR for
   fine-tuning.
3. Log train/val loss and val PSNR (Kelvin) every epoch to TensorBoard.
   Validate on VAL-split days. Early stopping. Save the best checkpoint by
   val metric along with the config.
4. Never touch TEST-split days during training or model selection.
5. Print GPU memory use and iterations/sec at the start so batch size can be
   tuned.
Run 2 epochs as a smoke test and show me the loss curve before any long run.
```

**B6.3 Experiments (only what you can finish)**
```
Run, one at a time, each with saved config and curves:
 (a) RIFE pretrained, no fine-tuning (from B6.1)
 (b) RIFE fine-tuned on our train days
 (c) one ablation (for example, with vs. without temporal-reversal
     augmentation)
Evaluate all on the TEST split with the B5 harness. Report mean +- std per
motion bin and per-sample paired comparison against Farneback.
```
If time allows, repeat (b) with 2 more seeds. If not, say "single seed" plainly.

**Milestone B checklist:**
- [ ] A trained checkpoint and its config exist
- [ ] Train/val curves look sane (you looked at them)
- [ ] Test-split table includes your model, whichever way it comes out
- [ ] You can state the dataset size (days, scans, crops) out loud

---

# B7 — Register the model and harden (Days 8–9)

**Prompt:**
```
1. Register the fine-tuned model in the method registry with version,
   dataset description, and training config; /methods reports it as ready.
   Include these details in every response that uses it.
2. /results serves ml/results/*.json (summary tables, per-bin results,
   confidence-vs-error correlation, training curves).
3. Re-run prepare_demo.py so the cached demo scenes include the new model.
4. Run pytest and the Milestone A checklist again.
5. Update the README: setup, reproducing evaluation and training, data
   source (NOAA GOES-16 on AWS), credits (RIFE MIT license, RAFT), known
   limitations. Do not commit data or checkpoints over 100 MB.
```

---

# Then: Frontend (Studio)

With the API stable, build the Studio on your template from the earlier plan: region selector, sequence playback, compare modes, analysis drawer, results page. Because the API already returns frames, metrics, confidence and provenance, the frontend work is mostly layout and interaction.

---

# If you fall behind: cut in this order

1. mp4 and NetCDF export (keep GIF, PNG, JSON)
2. Second seed and the ablation
3. Fine-tuning → present pretrained RIFE versus classical and say fine-tuning is in progress
4. Background job queue (keep the job-ready function signatures)

**Never cut:** the date-based split, Kelvin metrics, OBSERVED/RECONSTRUCTED labels, cached demo scenes, and a limitations note.
