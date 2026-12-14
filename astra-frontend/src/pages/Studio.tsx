import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { Play, RotateCcw, Search } from "lucide-react";
import { api } from "../api/client";
import { SAMPLE } from "../sample/sample";
import { errorText, isOffline, useDataMode, useMethods, useScenes } from "../api/hooks";
import type { BBox, ReconstructRequest, ReconstructResponse, RegionResponse, Scene } from "../api/types";
import { ErrorState, FrameBadge, FrameImg, Notice, Skeleton } from "../components/ui";
import { fmtT, methodLabel, minutesBetween, tValuesFor, tValuesForGroundTruth, utcDate, utcTime } from "../lib/format";
import { RegionSelector } from "./studio/RegionSelector";
import { MissionBar } from "./studio/MissionBar";
import { Viewer } from "./studio/Viewer";
import { AnalysisDrawer } from "./studio/AnalysisDrawer";
import "../styles/studio.css";

type FrameChoice = "gt" | 1 | 3 | 9;
const BAD = new Set(["dropout", "bad_pixels"]);

interface RunState {
  status: "idle" | "running" | "done" | "error";
  stage?: string;
  error?: string;
  region?: RegionResponse;
  recon?: ReconstructResponse;
  request?: ReconstructRequest;
  receivedAt?: Date;
  elapsedMs?: number;
}

function SceneLibrary({
  scenes,
  selected,
  onSelect,
  live,
  locked,
}: {
  scenes: Scene[];
  selected: string | null;
  onSelect: (s: Scene) => void;
  live: boolean;
  locked: boolean;
}) {
  const [q, setQ] = useState("");
  const list = scenes.filter((s) => !q || s.id.includes(q) || utcDate(`${s.date}T00:00:00Z`).toLowerCase().includes(q.toLowerCase()));
  return (
    <div className="library">
      <label className="search">
        <Search size={14} aria-hidden />
        <input
          type="search"
          placeholder="Filter by date, e.g. 2024-06"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          aria-label="Filter scenes by date"
        />
      </label>
      <ul className="scene-list" role="listbox" aria-label="Scenes">
        {list.map((s) => {
          const bad = s.scans.filter((x) => BAD.has(x.quality_status)).length;
          return (
            <li key={s.id}>
              <button
                role="option"
                aria-selected={s.id === selected}
                className={`scene-item ${s.id === selected ? "on" : ""}`}
                onClick={() => onSelect(s)}
                disabled={locked && s.id !== selected}
              >
                <span className="thumb">
                  {live && <img
                    src={api.previewUrl(s.id, 0, 256)}
                    alt=""
                    loading="lazy"
                    onError={(e) => ((e.currentTarget.style.visibility = "hidden"))}
                  />}
                </span>
                <span className="scene-meta">
                  <span className="scene-date">{utcDate(`${s.date}T00:00:00Z`)}</span>
                  <span className="small muted">
                    {s.hours.map((h) => h.slice(-2) + ":00").join(", ")} UTC, {s.scan_count} scans
                  </span>
                  {bad > 0 && <span className="small warn-text">{bad} unusable scan{bad > 1 ? "s" : ""}</span>}
                </span>
              </button>
            </li>
          );
        })}
        {list.length === 0 && <li className="small muted pad">No scenes match.</li>}
      </ul>
    </div>
  );
}

function ScanPicker({
  scene,
  t0,
  t1,
  onChange,
  locked,
}: {
  scene: Scene;
  t0: number;
  t1: number;
  onChange: (t0: number, t1: number) => void;
  locked: boolean;
}) {
  const scans = scene.scans;
  const span = minutesBetween(scans[t0].timestamp_start, scans[t1].timestamp_start);
  const held = scans.slice(t0 + 1, t1);
  return (
    <div className="scans">
      <div className="scan-strip" role="group" aria-label="Scans in this scene. Click to set T0, then T1.">
        {scans.map((s) => {
          const role = s.scan_index === t0 ? "t0" : s.scan_index === t1 ? "t1" : s.scan_index > t0 && s.scan_index < t1 ? "held" : "";
          const bad = BAD.has(s.quality_status);
          return (
            <button
              key={s.scan_index}
              className={`scan ${role} ${bad ? "bad" : ""}`}
              disabled={bad || locked}
              title={`${utcTime(s.timestamp_start)}, ${s.quality_status}${bad ? " (cannot be used)" : ""}`}
              onClick={() => {
                if (s.scan_index < t1 && s.scan_index !== t0) onChange(s.scan_index, t1);
                else if (s.scan_index > t0) onChange(t0, s.scan_index);
              }}
              aria-label={`Scan ${s.scan_index}, ${utcTime(s.timestamp_start)}, ${s.quality_status}${role === "t0" ? ", T0" : role === "t1" ? ", T1" : role === "held" ? ", held back" : ""}`}
            >
              <span className={`q ${s.quality_status}`} aria-hidden />
              <span className="num">{utcTime(s.timestamp_start).replace(" UTC", "")}</span>
              {role && <span className="scan-role">{role === "held" ? "GT" : role.toUpperCase()}</span>}
            </button>
          );
        })}
      </div>
      <div className="pickers">
        <label className="field">
          <span>T0 (start)</span>
          <select disabled={locked} value={t0} onChange={(e) => onChange(Number(e.target.value), Math.max(t1, Number(e.target.value) + 1))}>
            {scans.slice(0, -1).map((s) => (
              <option key={s.scan_index} value={s.scan_index} disabled={BAD.has(s.quality_status)}>
                #{s.scan_index} {utcTime(s.timestamp_start)} {BAD.has(s.quality_status) ? `(${s.quality_status})` : ""}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>T1 (end)</span>
          <select disabled={locked} value={t1} onChange={(e) => onChange(t0, Number(e.target.value))}>
            {scans
              .filter((s) => s.scan_index > t0)
              .map((s) => (
                <option key={s.scan_index} value={s.scan_index} disabled={BAD.has(s.quality_status)}>
                  #{s.scan_index} {utcTime(s.timestamp_start)} {BAD.has(s.quality_status) ? `(${s.quality_status})` : ""}
                </option>
              ))}
          </select>
        </label>
      </div>
      <p className="small muted">
        <span className="num">{span} min</span> gap, {held.length} held-back scan{held.length === 1 ? "" : "s"} in between
        {held.length > 0 && " to score against"}.
      </p>
    </div>
  );
}

export default function Studio() {
  const [params, setParams] = useSearchParams();
  const scenes = useScenes();
  const methodsQ = useMethods();
  const mode = useDataMode();
  const isSample = mode === "sample";

  const [sceneId, setSceneId] = useState<string | null>(params.get("scene"));
  const [t0, setT0] = useState(Number(params.get("t0") ?? 0));
  const [t1, setT1] = useState(Number(params.get("t1") ?? 3));
  const [bbox, setBbox] = useState<BBox | null>(() => {
    const b = params.get("bbox")?.split(",").map(Number);
    return b && b.length === 4 && b.every((n) => Number.isFinite(n)) ? (b as BBox) : null;
  });
  const [selMethods, setSelMethods] = useState<string[]>(() => params.get("methods")?.split(",").filter(Boolean) ?? []);
  const [frames, setFrames] = useState<FrameChoice>("gt");
  const [run, setRun] = useState<RunState>({ status: "idle" });
  const [viewMethod, setViewMethod] = useState<string>("");
  const [frameIdx, setFrameIdx] = useState(1);
  const [editing, setEditing] = useState(true);
  const abortRef = useRef<AbortController | null>(null);

  const scene = useMemo(() => scenes.data?.scenes.find((s) => s.id === sceneId) ?? null, [scenes.data, sceneId]);
  const methodList = methodsQ.data?.methods ?? [];
  const ready = methodList.filter((m) => m.status === "ready");

  // Sample mode: the recording covers exactly one request, so lock to it.
  useEffect(() => {
    if (!isSample) return;
    setSceneId(SAMPLE.sceneId);
    setT0(SAMPLE.t0);
    setT1(SAMPLE.t1);
    setBbox(SAMPLE.bbox);
    setSelMethods(SAMPLE.methods);
  }, [isSample]);

  // Defaults once data arrives
  useEffect(() => {
    if (!sceneId && scenes.data?.scenes.length) setSceneId(scenes.data.scenes[0].id);
  }, [scenes.data, sceneId]);
  useEffect(() => {
    if (!selMethods.length && ready.length) {
      const pref = ["linear", "farneback", "rife_astra"].filter((m) => ready.some((r) => r.id === m));
      setSelMethods(pref.length ? pref : [ready[0].id]);
    }
  }, [ready, selMethods.length]);
  useEffect(() => {
    if (!scene) return;
    if (t1 >= scene.scan_count || t0 >= t1) {
      setT0(0);
      setT1(Math.min(3, scene.scan_count - 1));
    }
  }, [scene, t0, t1]);

  const scanTimes = scene?.scans.map((s) => s.timestamp_start) ?? [];
  const heldCount = Math.max(0, t1 - t0 - 1);
  const effectiveFrames: FrameChoice = frames === "gt" && heldCount === 0 ? 1 : frames;
  const tValues = useMemo(() => {
    if (!scene) return [];
    if (isSample) return SAMPLE.tValues;
    return effectiveFrames === "gt" ? tValuesForGroundTruth(t0, t1, scanTimes) : tValuesFor(effectiveFrames);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene, t0, t1, effectiveFrames, isSample]);

  const canRun = !!scene && !!bbox && selMethods.length > 0 && tValues.length > 0 && run.status !== "running";

  const doRun = useCallback(async () => {
    if (!scene || !bbox) return;
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    const req: ReconstructRequest = { scene_id: scene.id, t0_scan: t0, t1_scan: t1, bbox, methods: selMethods, t_values: tValues };
    setParams(
      { scene: scene.id, t0: String(t0), t1: String(t1), bbox: bbox.join(","), methods: selMethods.join(",") },
      { replace: true },
    );
    const started = performance.now();
    try {
      setRun({ status: "running", stage: "Cropping observed scans at native resolution" });
      const region = await api.region({ scene_id: scene.id, t0_scan: t0, t1_scan: t1, bbox }, ac.signal);
      setRun({ status: "running", stage: `Reconstructing ${tValues.length} frame${tValues.length > 1 ? "s" : ""} with ${selMethods.length} method${selMethods.length > 1 ? "s" : ""}`, region });
      const recon = await api.reconstruct(req, ac.signal);
      setRun({
        status: "done",
        region,
        recon,
        request: req,
        receivedAt: new Date(),
        elapsedMs: performance.now() - started,
      });
      // Open on the model if it returned an image, otherwise on the first method that did.
      const withImage = (m: string) => recon.results.some((r) => r.method === m && !!r.image);
      setViewMethod(
        (withImage("rife_astra") && "rife_astra") || selMethods.find(withImage) || selMethods[selMethods.length - 1],
      );
      setFrameIdx(1);
      setEditing(false);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setRun({ status: "error", error: errorText(e), stage: isOffline(e) ? "offline" : undefined });
    }
  }, [scene, bbox, t0, t1, selMethods, tValues, setParams]);

  // Deep link from the Demo page: ?run=1 runs immediately once data is ready.
  const autoRan = useRef(false);
  useEffect(() => {
    if (autoRan.current || params.get("run") !== "1") return;
    if (scene && bbox && selMethods.length && tValues.length) {
      autoRan.current = true;
      doRun();
    }
  }, [params, scene, bbox, selMethods, tValues, doRun]);

  const toggleMethod = (id: string) =>
    setSelMethods((m) => (m.includes(id) ? m.filter((x) => x !== id) : [...m, id]));

  const currentRecon = useMemo(() => {
    if (run.status !== "done" || !run.recon || !run.region) return null;
    const recs = run.recon.results.filter((r) => r.method === viewMethod).sort((a, b) => a.t - b.t);
    return frameIdx >= 1 && frameIdx <= recs.length ? recs[frameIdx - 1] : null;
  }, [run, viewMethod, frameIdx]);

  const bboxLabel = bbox ? `${bbox[3] - bbox[1]} × ${bbox[2] - bbox[0]} px at [${bbox.join(", ")}]` : "";

  return (
    <div className="page studio">
      <div className="studio-grid">
        {/* -------- setup column -------- */}
        <section className="setup" aria-label="Set up a reconstruction">
          <header className="studio-head">
            <h1 className="display">Studio</h1>
            <p className="small muted">Pick two real scans, a region and the methods to compare.</p>
          </header>

          {isSample && (
            <div className="sample-chip" role="status" title="No backend found. This run is locked to the one request recorded from the backend: 5 Jan 2024, scans 0 to 3, a 256 × 256 px crop, frames at the two held-back scans.">
              <span className="badge neutral">SAMPLE</span>
              <span className="hud">Locked to the recorded run</span>
            </div>
          )}

          <div className="step" data-reveal style={{ transitionDelay: "80ms" }}>
            <h2 className="step-h">
              <span className="num">1</span> Scene
            </h2>
            {scenes.isLoading && <Skeleton h={220} />}
            {!!scenes.error && <ErrorState error={scenes.error} what="the scene list" onRetry={() => scenes.refetch()} />}
            {scenes.data && (
              <SceneLibrary
                live={mode === "live"}
                locked={isSample}
                scenes={scenes.data.scenes}
                selected={sceneId}
                onSelect={(s) => {
                  setSceneId(s.id);
                  setT0(0);
                  setT1(Math.min(3, s.scan_count - 1));
                  setEditing(true);
                }}
              />
            )}
          </div>

          {scene && (
            <div className="step" data-reveal>
              <h2 className="step-h">
                <span className="num">2</span> Scans
              </h2>
              <ScanPicker
                locked={isSample}
                scene={scene}
                t0={t0}
                t1={t1}
                onChange={(a, b) => {
                  setT0(a);
                  setT1(b);
                }}
              />
            </div>
          )}

          <div className="step" data-reveal>
            <h2 className="step-h">
              <span className="num">3</span> Methods
            </h2>
            {methodsQ.isLoading && <Skeleton h={160} />}
            {!!methodsQ.error && <ErrorState error={methodsQ.error} what="the method list" onRetry={() => methodsQ.refetch()} />}
            <ul className="method-list">
              {methodList.map((m) => {
                const notRecorded = isSample && !SAMPLE.methods.includes(m.id);
                const disabled = m.status !== "ready" || notRecorded;
                return (
                  <li key={m.id}>
                    <label className={`method ${disabled ? "disabled" : ""}`} title={m.notes}>
                      <input
                        type="checkbox"
                        checked={selMethods.includes(m.id)}
                        disabled={disabled}
                        onChange={() => toggleMethod(m.id)}
                      />
                      <span className="method-body">
                        <span className="method-name">
                          {methodLabel(m.id)}
                          <span className={`badge ${disabled ? "warn" : "neutral"}`}>{notRecorded && m.status === "ready" ? "live only" : disabled ? m.status : m.kind}</span>
                        </span>
                        <span className="small muted">
                          {notRecorded && m.status === "ready" ? "Not in the recorded sample. Needs the live backend." : disabled ? m.notes : m.description}
                        </span>
                      </span>
                    </label>
                  </li>
                );
              })}
            </ul>
          </div>

          <div className="step" data-reveal>
            <h2 className="step-h">
              <span className="num">4</span> Frames in between
            </h2>
            <div className="seg" role="group" aria-label="Number of in-between frames">
              <button aria-pressed={isSample || effectiveFrames === "gt"} disabled={heldCount === 0 || isSample} onClick={() => setFrames("gt")}>
                At held-back scans ({heldCount})
              </button>
              {[1, 3, 9].map((n) => (
                <button key={n} disabled={isSample} aria-pressed={!isSample && effectiveFrames === n} onClick={() => setFrames(n as FrameChoice)}>
                  {n}
                </button>
              ))}
            </div>
            <p className="small muted">
              t = {tValues.map((t) => fmtT(t)).join(", ") || "none"}.{" "}
              {effectiveFrames === "gt"
                ? "Each lands on a real scan, so every frame gets scored."
                : "Only frames that land on a real scan get metrics."}
            </p>
          </div>

          <div className="run-row">
            <button className="btn run" disabled={!canRun} onClick={doRun}>
              <Play size={16} aria-hidden /> {run.status === "running" ? "Running" : "Run reconstruction"}
            </button>
            {run.status === "done" && (
              <button className="btn ghost" onClick={() => setEditing((e) => !e)}>
                <RotateCcw size={16} aria-hidden /> {editing ? "Back to results" : "Change region"}
              </button>
            )}
          </div>
        </section>

        {/* -------- work area -------- */}
        <section className="work" aria-label="Region and results" aria-busy={run.status === "running"}>
          <MissionBar
            stage={run.status === "running" ? 1 : run.status === "done" && !editing ? 2 : 0}
            scene={scene}
            t0={t0}
            t1={t1}
            bbox={bbox}
            methods={selMethods.length}
            frames={tValues.length}
          />
          {run.status === "error" && (
            <Notice tone="error" title={run.stage === "offline" ? "Backend offline" : "The backend rejected this run"}>
              <p>{run.error}</p>
              {!run.stage && (
                <p className="small muted">
                  Common causes: the box touches space or bad pixels, a scan is marked as dropout, or a method is not
                  ready. Move the box onto the disk and try again.
                </p>
              )}
            </Notice>
          )}

          {run.status === "running" && (
            <div className="running frame-panel">
              <div className="scanbar" aria-hidden />
              <ol className="run-steps">
                {["Crop the observed scans", "Reconstruct the frames", "Score against real scans"].map((t, i) => {
                  const state = !run.region ? (i === 0 ? "now" : "next") : i === 0 ? "done" : i === 1 ? "now" : "next";
                  return (
                    <li key={t} className={state}>
                      <span className="num">{String(i + 1).padStart(2, "0")}</span>
                      <span>{t}</span>
                      <span className="hud">{state === "done" ? "done" : state === "now" ? "working" : "waiting"}</span>
                    </li>
                  );
                })}
              </ol>
              <p className="hud">{run.stage}</p>
              {run.region && (
                <div className="running-frames">
                  {[run.region.t0, ...run.region.ground_truths, run.region.t1].map((f, i) => (
                    <figure key={f.scene_scan_index} style={{ animationDelay: `${i * 90}ms` }}>
                      <FrameImg src={f.image} alt={`Observed scan ${utcTime(f.timestamp_start)}`} />
                      <figcaption className="small">
                        <FrameBadge kind="observed" /> {utcTime(f.timestamp_start)}
                      </figcaption>
                    </figure>
                  ))}
                </div>
              )}
            </div>
          )}

          {scene && (editing || run.status !== "done") && run.status !== "running" && (
            <RegionSelector
              locked={isSample}
              sceneId={scene.id}
              scan={t0}
              scanLabel={`${utcDate(scene.scans[t0]?.timestamp_start ?? "")}, ${utcTime(scene.scans[t0]?.timestamp_start ?? "")} (T0)`}
              bbox={bbox}
              onChange={setBbox}
            />
          )}

          {!scene && !scenes.isLoading && !scenes.error && (
            <p className="muted">Choose a scene to see its full-disk preview.</p>
          )}

          {run.status === "done" && !editing && run.region && run.recon && run.request && (
            <div className="results-area" key={`${viewMethod}-done`}>
              <div className="results-head">
                <div>
                  <h2 className="h3">
                    {utcDate(run.region.t0.timestamp_start)}, {utcTime(run.region.t0.timestamp_start)} to{" "}
                    {utcTime(run.region.t1.timestamp_start)}
                  </h2>
                  <p className="small muted">
                    {run.recon.bbox_size[1]} × {run.recon.bbox_size[0]} px native crop, {run.recon.n_pixels.toLocaleString()}{" "}
                    pixels, units {run.recon.units}. {run.recon.results.some((r) => r.cached) ? "Some outputs were served from cache." : ""}
                  </p>
                </div>
              </div>
              <div className="results-grid">
                <Viewer
                  region={run.region}
                  results={run.recon.results}
                  methods={run.request.methods}
                  method={viewMethod}
                  onMethod={setViewMethod}
                  index={frameIdx}
                  onIndex={setFrameIdx}
                  bboxLabel={bboxLabel}
                />
                <AnalysisDrawer
                  response={run.recon}
                  request={run.request}
                  current={currentRecon}
                  receivedAt={run.receivedAt!}
                  elapsedMs={run.elapsedMs!}
                />
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
