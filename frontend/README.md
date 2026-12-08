# ASTRA frontend

Web interface for ASTRA (Atmospheric State Temporal Reconstruction using AI). It talks to the
FastAPI backend described in `docs/FRONTEND_HANDOFF.md` and shows only what that backend returns.

Stack: Vite, React 19, TypeScript, React Router, TanStack Query, three.js with React Three Fiber,
GSAP ScrollTrigger and Lenis for scroll motion, lucide icons. Fonts are self-hosted.

## Run it next to the backend

1. Start the backend on the same machine (from `D:\EDI\astra-backend`):

   ```bat
   run.bat
   ```

   or `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.

2. In this folder:

   ```bash
   npm install
   npm run dev
   ```

3. Open http://localhost:5173. The header badge turns green when `/health` answers.

The backend's default CORS list already allows `localhost:5173`, `5174` and `3000`.

### Backend on another address

Copy `.env.example` to `.env` and set:

```
VITE_API_URL=http://192.168.1.42:8000
```

Then add the frontend's origin on the backend side, for example
`$env:ASTRA_CORS_ORIGINS = "http://192.168.1.50:5173"`. Keep port 8000 off the public internet.

### Production build

```bash
npm run build      # type-checks, then writes dist/
npm run preview    # serves dist/ on http://localhost:4173
```

`dist/` is static and can be served by any web server. Use a fallback to `index.html` for
client-side routes (`/studio`, `/results` and so on). `VITE_API_URL` is baked in at build time.

## Working without the backend (sample mode)

The site checks `/health` once at start-up. If no backend answers, it switches to **sample mode**: every
page works from real responses recorded from the backend (`src/sample`, copied from `docs/api_examples`).
The header chip shows `Sample` (orange) or `Live` (green); click it for details.

```bash
npm run dev:sample     # forces sample mode and never contacts a backend
```

What sample mode contains, and what it does not:

- All JSON is a verbatim recording: 45 scenes, methods, demo list, `/results` (560 samples' summary), one
  `/region` and one `/reconstruct` response, and one full-disk preview.
- The recording covers **one request**: 5 Jan 2024, scans 0 to 3, a 256 x 256 px crop, t = 1/3 for linear,
  Farneback and the ASTRA model. The Studio and Demo lock to it and say so.
- Recorded reconstruction images were truncated in the docs. The **linear** frame, its residual map and its
  confidence map are recomputed in the browser from the recorded real T0 and T1 frames (exact: linear is
  `(1 - t) * T0 + t * T1` in Kelvin; the recomputed RMSE matches the backend's within display quantisation).
  Farneback and ASTRA show their real metrics but report "Image was cut from the recording".
- Nothing is invented. Items that need the live backend say so.

Set `VITE_DATA=live` to disable the sample fallback entirely (the UI then shows "Backend offline").

## Pages

| Route | Palette | Motion | Endpoints |
|---|---|---|---|
| `/` Story | Console (graphite, signal orange) | 3D NASA GOES-R model, scrambling telemetry, drag-through-the-gap scrubber on real frames | `/demo-scenes`, `/methods`, `/scenes/{id}/preview`, `/region`, `/reconstruct`, `/results` |
| `/studio` | Instrument (blue-graphite, ice) | Scan-line reveals, drawer slide | `/scenes`, `/scenes/{id}/preview`, `/methods`, `/region`, `/reconstruct`, `/export` |
| `/demo` | Gold on warm black | Light ribbons between T0 and T1, frame playback | `/demo-scenes`, `/methods`, `/region`, `/reconstruct` |
| `/results` | Chart room (ink blue, periwinkle) | Bars rise, lines draw | `/results` |
| `/methods` | Flow (deep teal) | Interactive motion field, sections slide in | `/methods`, `/demo-scenes`, `/region`, `/reconstruct` |
| `/about`, `/privacy`, `/terms` | Sand on warm graphite | Disk develops as you scroll | `/health`, `/scenes`, `/scenes/{id}/preview` |

Studio deep links: `/studio?scene=<id>&t0=0&t1=3&bbox=y0,x0,y1,x1&methods=linear,rife_astra&run=1`.

## Rules the UI follows

- Every image carries an OBSERVED or RECONSTRUCTED badge taken from the backend's `kind`.
- Metrics are shown in Kelvin with the crop size and the 170-340 K range.
- Scores appear only when the backend matched a real scan (`ground_truth_matched`).
- Legacy, training and planned methods are greyed out with the backend's note.
- In live mode with the backend down, the UI says "Backend offline". In sample mode every number and
  picture is a recorded or exactly recomputed one, and is labelled as such.
- `/results` interval tables and the per-sample scatter are grouped in the browser from `samples`.
  Training curves and paired tests are not shown because the API does not return them.
- Reconstruction time is measured in the browser, since `/reconstruct` returns no timing field.

## Assets and credits

- `public/models/GOES-R.glb`: NASA GOES-R spacecraft model, from
  https://science.nasa.gov/mission/goes-spacecraft-3d-model/
- Satellite imagery: NOAA GOES-16 ABI Band 13, served live by the ASTRA backend.
- Practical-RIFE v4.25 (MIT, hzwer), torchvision RAFT-Small, OpenCV Farneback.

The Privacy Policy and Terms pages are starting templates with highlighted placeholders. Have them
reviewed before any public launch.
