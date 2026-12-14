/**
 * Sample mode: serves real backend responses that were recorded by the
 * backend author (docs/api_examples), so every page works without a running
 * backend. Nothing here is invented:
 *  - all JSON is a verbatim recording from the ASTRA backend;
 *  - reconstruction images that were truncated in the recording are left
 *    empty, except for the linear method, which is recomputed in the browser
 *    from the recorded real T0 and T1 frames (see compute.ts).
 * The recording covers ONE request: scene 2024-01-05, scans 0 to 3, a
 * 256 x 256 crop, t = 1/3. The UI locks the Studio to it in sample mode.
 */
import type { ReconResult, ReconstructResponse, RegionResponse } from "../api/types";
import { decodeKelvin, kelvinToDisplay, linearBlend, linearConfidence, residual } from "./compute";

import healthJson from "./health.json";
import methodsJson from "./methods.json";
import scenesJson from "./scenes.json";
import demoJson from "./demo_scenes.json";
import resultsJson from "./results.json";
import regionJson from "./region.json";
import reconJson from "./reconstruct.json";
import previewJson from "./scene_preview.json";

const strip = <T>(o: T): T => {
  const { _recorded_from, _truncated_base64_uris, ...rest } = o as Record<string, unknown>;
  void _recorded_from;
  void _truncated_base64_uris;
  return rest as T;
};

export const SAMPLE = {
  sceneId: regionJson.scene_id,
  t0: (reconJson as { t0_scan: number }).t0_scan,
  t1: (reconJson as { t1_scan: number }).t1_scan,
  bbox: regionJson.bbox as [number, number, number, number],
  methods: Array.from(new Set((reconJson.results as { method: string }[]).map((r) => r.method))),
  tValues: Array.from(new Set((reconJson.results as { t: number }[]).map((r) => r.t))),
  recordedAt: (healthJson as { _recorded_from: { recorded_at: string } })._recorded_from.recorded_at,
  previewScan: 0,
};

const validUri = (s?: string) => !!s && s.startsWith("data:image/png;base64,") && !s.includes("[truncated") && s.length > 200;

export const sample = {
  health: () => strip(healthJson),
  methods: () => strip(methodsJson),
  scenes: () => strip(scenesJson),
  demoScenes: () => strip(demoJson),
  results: () => strip(resultsJson),
  region: (): RegionResponse => strip(regionJson) as unknown as RegionResponse,
  preview: (sceneId: string, scan: number): string | null =>
    sceneId === SAMPLE.sceneId && scan === SAMPLE.previewScan ? previewJson.image_data_uri : null,

  async reconstruct(): Promise<ReconstructResponse> {
    const rec = strip(reconJson) as unknown as ReconstructResponse;
    const region = sample.region();
    const [k0, k1] = await Promise.all([decodeKelvin(region.t0.image!), decodeKelvin(region.t1.image!)]);
    const results: ReconResult[] = await Promise.all(
      rec.results.map(async (r) => {
        const out: ReconResult = { ...r };
        if (!validUri(r.image)) out.image = undefined;
        if (r.residual && !validUri(r.residual.image)) out.residual = { ...r.residual, image: undefined };
        if (r.confidence && !validUri(r.confidence.image)) out.confidence = { ...r.confidence, image: undefined };
        if (r.method === "linear") {
          // Linear is exactly reproducible from the real frames.
          const pred = linearBlend(k0, k1, r.t);
          out.image = kelvinToDisplay(pred);
          const g = typeof r.ground_truth_matched === "object" && r.ground_truth_matched
            ? region.ground_truths.find((x) => x.scene_scan_index === (r.ground_truth_matched as { scene_scan_index: number }).scene_scan_index)
            : null;
          if (g?.image && out.residual) {
            const res = residual(pred, await decodeKelvin(g.image));
            out.residual = { ...out.residual, image: res.image };
          }
          if (out.confidence) out.confidence = { ...out.confidence, image: linearConfidence(k0, k1).image };
          out.method_metadata = { ...(r.method_metadata ?? {}), computed_in_browser: true };
        }
        return out;
      }),
    );
    return { ...rec, results };
  },
};
