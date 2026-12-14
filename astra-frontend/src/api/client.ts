import type {
  DemoScenesResponse,
  ExportRequest,
  Health,
  MethodInfo,
  ReconstructRequest,
  ReconstructResponse,
  RegionRequest,
  RegionResponse,
  ResultsResponse,
  ScenesResponse,
} from "./types";
import { sample } from "../sample/sample";

/** Backend base URL. Set VITE_API_URL in .env to point at another machine. */
export const API_URL: string = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

/**
 * Data mode.
 *  - "live":   the ASTRA backend answered /health.
 *  - "sample": no backend; pages use real responses recorded from the backend.
 * VITE_DATA=live or VITE_DATA=sample forces a mode; otherwise it is detected.
 */
export type DataMode = "live" | "sample";
const forced = import.meta.env.VITE_DATA as DataMode | undefined;

let mode: DataMode | null = forced === "live" || forced === "sample" ? forced : null;
const listeners = new Set<(m: DataMode) => void>();

async function probe(): Promise<DataMode> {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 2500);
  try {
    const res = await fetch(`${API_URL}/health`, { signal: ac.signal });
    if (!res.ok) return "sample";
    const body = await res.json();
    return body && body.status === "ok" && "num_scenes" in body ? "live" : "sample";
  } catch {
    return "sample";
  } finally {
    clearTimeout(timer);
  }
}

const ready: Promise<DataMode> = mode ? Promise.resolve(mode) : probe().then((m) => (mode = m));
ready.then((m) => listeners.forEach((l) => l(m)));

export const dataMode = {
  ready,
  get current(): DataMode | null {
    return mode;
  },
  subscribe(fn: (m: DataMode) => void) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
};

export type ApiErrorKind = "offline" | "http" | "sample";

export class ApiError extends Error {
  kind: ApiErrorKind;
  status: number | null;
  detail: string;
  constructor(kind: ApiErrorKind, status: number | null, detail: string) {
    super(detail);
    this.kind = kind;
    this.status = status;
    this.detail = detail;
  }
}

function detailToString(detail: unknown): string {
  if (typeof detail === "string") return detail.replace(/^"|"$/g, "");
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (typeof d === "object" && d && "msg" in d ? String((d as { msg: unknown }).msg) : JSON.stringify(d)))
      .join("; ");
  }
  return JSON.stringify(detail);
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("offline", null, `Backend offline. No response from ${API_URL}.`);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body && "detail" in body) detail = detailToString(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError("http", res.status, detail);
  }
  return res;
}

const pause = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Runs the live call, or the sample one when no backend is available. */
async function route<T>(live: () => Promise<T>, fromSample: () => T | Promise<T>, delay = 180): Promise<T> {
  const m = await ready;
  if (m === "live") return live();
  await pause(delay); // keeps loading states visible and transitions smooth
  return fromSample();
}

const getJSON = async <T>(path: string) => (await request(path)).json() as Promise<T>;
const postJSON = async <T>(path: string, body: unknown, signal?: AbortSignal) =>
  (
    await request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    })
  ).json() as Promise<T>;

export const api = {
  health: () => route(() => getJSON<Health>("/health"), () => sample.health() as unknown as Health),
  methods: () => route(() => getJSON<{ methods: MethodInfo[] }>("/methods"), () => sample.methods() as { methods: MethodInfo[] }),
  scenes: () => route(() => getJSON<ScenesResponse>("/scenes"), () => sample.scenes() as unknown as ScenesResponse),
  demoScenes: () => route(() => getJSON<DemoScenesResponse>("/demo-scenes"), () => sample.demoScenes() as unknown as DemoScenesResponse),
  results: () => route(() => getJSON<ResultsResponse>("/results"), () => sample.results() as unknown as ResultsResponse),
  region: (body: RegionRequest, signal?: AbortSignal) =>
    route(() => postJSON<RegionResponse>("/region", { include_png: true, ...body }, signal), () => sample.region(), 650),
  reconstruct: (body: ReconstructRequest, signal?: AbortSignal) =>
    route(() => postJSON<ReconstructResponse>("/reconstruct", { include_png: true, ...body }, signal), () => sample.reconstruct(), 900),

  previewUrl: (sceneId: string, scan = 0, size = 1024) =>
    `${API_URL}/scenes/${encodeURIComponent(sceneId)}/preview?scan=${scan}&size=${size}`,

  /** Full-disk preview: object URL (live) or the recorded image (sample). */
  previewImage: (sceneId: string, scan = 0, size = 1024) =>
    route(
      async () => {
        const res = await request(`/scenes/${encodeURIComponent(sceneId)}/preview?scan=${scan}&size=${size}`);
        return URL.createObjectURL(await res.blob());
      },
      () => {
        const uri = sample.preview(sceneId, scan);
        if (!uri) throw new ApiError("sample", null, "Not in the recorded sample. Only 5 Jan 2024, scan 0 was recorded.");
        return uri;
      },
      120,
    ),

  async exportFile(body: ExportRequest): Promise<string> {
    const m = await ready;
    if (m === "sample") {
      if (body.format !== "json") throw new ApiError("sample", null, "GIF and PNG export need the live backend.");
      // JSON export in sample mode: the recorded response, as returned by the backend.
      const recon = await sample.reconstruct();
      const payload = { ...recon, results: recon.results.filter((r) => r.method === body.method).map(({ image, ...r }) => (void image, r)) };
      const blob = new Blob([JSON.stringify({ note: "Recorded sample response (no backend)", ...payload }, null, 2)], { type: "application/json" });
      return triggerDownload(blob, `astra_sample_${body.method}.json`);
    }
    const res = await request("/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const disposition = res.headers.get("Content-Disposition") || "";
    const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition);
    const filename = match ? decodeURIComponent(match[1]) : `astra_${body.scene_id}_${body.method}.${body.format}`;
    return triggerDownload(await res.blob(), filename);
  },
};

function triggerDownload(blob: Blob, filename: string): string {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
  return filename;
}
