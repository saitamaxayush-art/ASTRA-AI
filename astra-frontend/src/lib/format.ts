import type { ReconResult, ResultSample, ResultsResponse } from "../api/types";

export const FULL_DISK = 5424;
export const MIN_CROP = 128;
export const MAX_CROP = 1024;
export const UI_MIN_CROP = 256;
export const KELVIN_MIN = 170;
export const KELVIN_MAX = 340;

export const fmt = (v: number | null | undefined, digits = 2, unit = ""): string =>
  v === null || v === undefined || Number.isNaN(v) ? "n/a" : `${v.toFixed(digits)}${unit ? ` ${unit}` : ""}`;

export const fmtT = (t: number) => t.toFixed(3).replace(/0+$/, "").replace(/\.$/, ".0");

export function utcTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")} UTC`;
}

export function utcDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

export function minutesBetween(a: string, b: string): number {
  return Math.round((new Date(b).getTime() - new Date(a).getTime()) / 60000);
}

/** Evenly spaced interior t values: n = 1 gives [0.5]; n = 3 gives [0.25, 0.5, 0.75]. */
export function tValuesFor(n: number): number[] {
  return Array.from({ length: n }, (_, i) => +((i + 1) / (n + 1)).toFixed(6));
}

/**
 * t values that land exactly on withheld scans between T0 and T1 (so metrics
 * can be computed), for when the user picks "match ground truth".
 */
export function tValuesForGroundTruth(t0: number, t1: number, scanTimes: string[]): number[] {
  const a = new Date(scanTimes[t0]).getTime();
  const b = new Date(scanTimes[t1]).getTime();
  const out: number[] = [];
  for (let i = t0 + 1; i < t1; i++) {
    const t = (new Date(scanTimes[i]).getTime() - a) / (b - a);
    out.push(+t.toFixed(6));
  }
  return out;
}

export function gtMatch(r: ReconResult): { scene_scan_index: number; timestamp_start: string; true_t: number } | null {
  const g = r.ground_truth_matched;
  if (g && typeof g === "object") return g;
  return null;
}

export const METHOD_LABEL: Record<string, string> = {
  linear: "Linear blend",
  farneback: "Farneback flow",
  farneback_bi: "Farneback (bidirectional)",
  raft: "RAFT-Small flow",
  raft_bi: "RAFT (bidirectional)",
  rife: "RIFE v4.25 (pretrained)",
  rife_astra: "ASTRA model (fine-tuned RIFE)",
  raft_refined: "RAFT + refinement U-Net",
  direct_synthesis: "Direct synthesis U-Net",
};

export const methodLabel = (id: string) => METHOD_LABEL[id] ?? id;

export const MOTION_BINS = ["low (<5 px)", "medium (5-12 px)", "high (>=12 px)"];

export interface Agg {
  n: number;
  rmse: number | null;
  mae: number | null;
  ssim: number | null;
  psnr: number | null;
  cold: number | null;
}

const mean = (xs: (number | null)[]): number | null => {
  const v = xs.filter((x): x is number => typeof x === "number" && Number.isFinite(x));
  return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null;
};

export function aggregate(samples: ResultSample[]): Agg {
  return {
    n: samples.length,
    rmse: mean(samples.map((s) => s.rmse)),
    mae: mean(samples.map((s) => s.mae)),
    ssim: mean(samples.map((s) => s.ssim)),
    psnr: mean(samples.map((s) => s.psnr_db)),
    cold: mean(samples.map((s) => s.cold_pixel_rmse)),
  };
}

/** Groups samples client-side by method and interval (the backend does not pre-aggregate this). */
export function byMethodAndInterval(r: ResultsResponse) {
  const methods = Object.keys(r.summary_by_method_and_motion_bin);
  const intervals = Array.from(new Set(r.samples.map((s) => s.interval))).sort(
    (a, b) => parseInt(a) - parseInt(b),
  );
  const table: Record<string, Record<string, Agg>> = {};
  for (const m of methods) {
    table[m] = {};
    for (const iv of intervals) table[m][iv] = aggregate(r.samples.filter((s) => s.method === m && s.interval === iv));
    table[m].all = aggregate(r.samples.filter((s) => s.method === m));
  }
  return { methods, intervals, table };
}

/** Sample-weighted mean RMSE across motion bins from the summary block. */
export function overallFromSummary(r: ResultsResponse, method: string): { rmse: number | null; n: number } {
  const bins = r.summary_by_method_and_motion_bin[method];
  if (!bins) return { rmse: null, n: 0 };
  let n = 0;
  let s = 0;
  for (const b of Object.values(bins)) {
    if (b.rmse?.mean == null) continue;
    n += b.n;
    s += b.rmse.mean * b.n;
  }
  return { rmse: n ? s / n : null, n };
}

export const intervalLabel = (iv: string) => iv.replace("_min", " min");
