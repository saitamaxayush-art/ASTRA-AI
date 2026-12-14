import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, Repeat, SkipBack, SkipForward, ZoomIn, ZoomOut, Maximize } from "lucide-react";
import type { ObservedFrame, ReconResult, RegionResponse } from "../../api/types";
import { DisplayNote, FrameBadge, FrameImg } from "../../components/ui";
import { fmtT, gtMatch, methodLabel, utcTime } from "../../lib/format";

export type ViewMode = "single" | "side" | "swipe" | "flicker";

export interface SeqFrame {
  key: string;
  kind: "observed" | "reconstructed";
  t: number;
  label: string;
  image?: string;
  recon?: ReconResult;
  observed?: ObservedFrame;
}

export function buildSequence(region: RegionResponse, results: ReconResult[], method: string): SeqFrame[] {
  const recs = results.filter((r) => r.method === method).sort((a, b) => a.t - b.t);
  return [
    { key: "t0", kind: "observed", t: 0, label: `T0 ${utcTime(region.t0.timestamp_start)}`, image: region.t0.image, observed: region.t0 },
    ...recs.map((r) => ({
      key: `${method}-${r.t}`,
      kind: "reconstructed" as const,
      t: r.t,
      label: `t = ${fmtT(r.t)}`,
      image: r.image,
      recon: r,
    })),
    { key: "t1", kind: "observed", t: 1, label: `T1 ${utcTime(region.t1.timestamp_start)}`, image: region.t1.image, observed: region.t1 },
  ];
}

/** Ground-truth frame for a reconstruction, if the backend matched one. */
export function gtFor(region: RegionResponse, r?: ReconResult): ObservedFrame | null {
  if (!r) return null;
  const m = gtMatch(r);
  if (!m) return null;
  return region.ground_truths.find((g) => g.scene_scan_index === m.scene_scan_index) ?? null;
}

/* ---------- zoom / pan shared by every pane ---------- */
function usePanZoom() {
  const [z, setZ] = useState({ s: 1, x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number } | null>(null);
  const onWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    setZ((p) => {
      const s = Math.min(8, Math.max(1, p.s * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      return s === 1 ? { s, x: 0, y: 0 } : { ...p, s };
    });
  }, []);
  const handlers = {
    onWheel,
    onPointerDown: (e: React.PointerEvent) => {
      if ((e.target as HTMLElement).closest(".swipe-handle")) return;
      drag.current = { x: e.clientX, y: e.clientY };
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    },
    onPointerMove: (e: React.PointerEvent) => {
      if (!drag.current) return;
      const dx = e.clientX - drag.current.x;
      const dy = e.clientY - drag.current.y;
      drag.current = { x: e.clientX, y: e.clientY };
      setZ((p) => (p.s === 1 ? p : { ...p, x: p.x + dx / p.s, y: p.y + dy / p.s }));
    },
    onPointerUp: () => (drag.current = null),
  };
  const style = { transform: `scale(${z.s}) translate(${z.x}px, ${z.y}px)` };
  return { z, setZ, handlers, style };
}

function Pane({
  title,
  kind,
  src,
  style,
  sub,
}: {
  title: string;
  kind: "observed" | "reconstructed";
  src?: string;
  style: React.CSSProperties;
  sub?: string;
}) {
  return (
    <figure className={`pane ${kind}`}>
      <figcaption>
        <FrameBadge kind={kind} />
        <span className="pane-title">{title}</span>
        {sub && <span className="muted small">{sub}</span>}
      </figcaption>
      <div className="pane-img">
        <div className="pz" style={style}>
          <FrameImg src={src} alt={`${kind} frame: ${title}`} pixelated />
        </div>
      </div>
    </figure>
  );
}

export function Viewer({
  region,
  results,
  methods,
  method,
  onMethod,
  index,
  onIndex,
  bboxLabel,
}: {
  region: RegionResponse;
  results: ReconResult[];
  methods: string[];
  method: string;
  onMethod: (m: string) => void;
  index: number;
  onIndex: (i: number) => void;
  bboxLabel: string;
}) {
  const [mode, setMode] = useState<ViewMode>("single");
  const [showGT, setShowGT] = useState(false);
  const [compareWith, setCompareWith] = useState<string>("gt");
  const [swipe, setSwipe] = useState(50);
  const [flickOn, setFlickOn] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [speed, setSpeed] = useState(1);
  const { z, setZ, handlers, style } = usePanZoom();
  const stageRef = useRef<HTMLDivElement>(null);

  const seq = useMemo(() => buildSequence(region, results, method), [region, results, method]);
  const cur = seq[Math.min(index, seq.length - 1)];
  const gt = gtFor(region, cur?.recon);

  // Comparison partner for side / swipe / flicker.
  const partner = useMemo(() => {
    if (!cur) return null;
    if (compareWith === "gt") {
      if (gt) return { title: `Held-back scan ${utcTime(gt.timestamp_start)}`, kind: "observed" as const, src: gt.image };
      return null;
    }
    const r = results.find((x) => x.method === compareWith && Math.abs(x.t - cur.t) < 1e-4);
    if (r) return { title: `${methodLabel(r.method)}, t = ${fmtT(r.t)}`, kind: "reconstructed" as const, src: r.image };
    if (cur.kind === "observed") return { title: cur.label, kind: "observed" as const, src: cur.image };
    return null;
  }, [cur, compareWith, gt, results]);

  // Playback
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      onIndex(index + 1 >= seq.length ? (loop ? 0 : index) : index + 1);
      if (!loop && index + 1 >= seq.length) setPlaying(false);
    }, 700 / speed);
    return () => clearInterval(id);
  }, [playing, index, seq.length, loop, speed, onIndex]);

  // Flicker
  useEffect(() => {
    if (mode !== "flicker") return;
    const id = setInterval(() => setFlickOn((f) => !f), 450);
    return () => clearInterval(id);
  }, [mode]);

  useEffect(() => {
    if (!gt) setShowGT(false);
  }, [gt]);

  // Keyboard: Space play/pause, arrows step.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, select, textarea, [role=application]")) return;
      if (e.key === " ") {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        onIndex(Math.min(seq.length - 1, index + 1));
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        onIndex(Math.max(0, index - 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [index, seq.length, onIndex]);

  if (!cur) return null;

  const mainTitle = showGT && gt ? `Held-back scan ${utcTime(gt.timestamp_start)}` : cur.recon ? `${methodLabel(method)}, ${cur.label}` : cur.label;
  const mainKind = showGT && gt ? "observed" : cur.kind;
  const mainSrc = showGT && gt ? gt.image : cur.image;

  return (
    <div className="viewer">
      <div className="viewer-bar">
        <div className="seg" role="group" aria-label="View mode">
          {(["single", "side", "swipe", "flicker"] as ViewMode[]).map((m) => (
            <button key={m} aria-pressed={mode === m} onClick={() => setMode(m)}>
              {{ single: "Single", side: "Side by side", swipe: "Swipe", flicker: "Flicker" }[m]}
            </button>
          ))}
        </div>
        <label className="field inline">
          <span>Method</span>
          <select value={method} onChange={(e) => onMethod(e.target.value)}>
            {methods.map((m) => (
              <option key={m} value={m}>
                {methodLabel(m)}
              </option>
            ))}
          </select>
        </label>
        {mode !== "single" && (
          <label className="field inline">
            <span>Compare with</span>
            <select value={compareWith} onChange={(e) => setCompareWith(e.target.value)}>
              <option value="gt">Held-back scan (when one exists)</option>
              {methods
                .filter((m) => m !== method)
                .map((m) => (
                  <option key={m} value={m}>
                    {methodLabel(m)}
                  </option>
                ))}
            </select>
          </label>
        )}
        {mode === "single" && (
          <button
            className="btn ghost sm"
            aria-pressed={showGT}
            disabled={!gt}
            title={gt ? "Toggle the real scan for this moment" : "No real scan exists at this t"}
            onClick={() => setShowGT((s) => !s)}
          >
            {showGT ? "Showing held-back scan" : "Show held-back scan"}
          </button>
        )}
        <div className="zoom">
          <button className="btn quiet sm" aria-label="Zoom out" onClick={() => setZ((p) => ({ ...p, s: Math.max(1, p.s / 1.4), ...(p.s / 1.4 <= 1 ? { x: 0, y: 0 } : {}) }))}>
            <ZoomOut size={16} />
          </button>
          <span className="num small">{z.s.toFixed(1)}×</span>
          <button className="btn quiet sm" aria-label="Zoom in" onClick={() => setZ((p) => ({ ...p, s: Math.min(8, p.s * 1.4) }))}>
            <ZoomIn size={16} />
          </button>
          <button className="btn quiet sm" aria-label="Reset zoom" onClick={() => setZ({ s: 1, x: 0, y: 0 })}>
            <Maximize size={16} />
          </button>
        </div>
      </div>

      <div className={`stage-view mode-${mode}`} ref={stageRef} {...handlers}>
        {mode === "single" && <Pane title={mainTitle} kind={mainKind} src={mainSrc} style={style} />}

        {mode === "side" && (
          <>
            <Pane title={cur.recon ? `${methodLabel(method)}, ${cur.label}` : cur.label} kind={cur.kind} src={cur.image} style={style} />
            {partner ? (
              <Pane title={partner.title} kind={partner.kind} src={partner.src} style={style} />
            ) : (
              <div className="pane empty">
                <p className="small muted">
                  {compareWith === "gt"
                    ? "No real scan exists at this t. Choose t values on the held-back scans to compare against ground truth."
                    : "This method has no frame at this t."}
                </p>
              </div>
            )}
          </>
        )}

        {mode === "swipe" && (
          <figure className="pane swipe">
            <figcaption>
              <span className="row">
                <FrameBadge kind={cur.kind} /> <span className="pane-title">{cur.recon ? methodLabel(method) : cur.label}</span>
              </span>
              <span className="row">
                {partner && <FrameBadge kind={partner.kind} />} <span className="pane-title">{partner?.title ?? "No partner frame"}</span>
              </span>
            </figcaption>
            <div className="pane-img">
              <div className="pz" style={style}>
                <FrameImg src={cur.image} alt="Left of divider" pixelated />
              </div>
              {partner && (
                <div className="pz over" style={{ ...style, clipPath: `inset(0 0 0 ${swipe}%)` }}>
                  <FrameImg src={partner.src} alt="Right of divider" pixelated />
                </div>
              )}
              <div className="swipe-line" style={{ left: `${swipe}%` }} aria-hidden />
              <input
                className="swipe-handle"
                type="range"
                min={0}
                max={100}
                value={swipe}
                onChange={(e) => setSwipe(Number(e.target.value))}
                aria-label="Swipe divider position"
              />
            </div>
          </figure>
        )}

        {mode === "flicker" &&
          (partner ? (
            <Pane
              title={flickOn ? partner.title : cur.recon ? `${methodLabel(method)}, ${cur.label}` : cur.label}
              kind={flickOn ? partner.kind : cur.kind}
              src={flickOn ? partner.src : cur.image}
              style={style}
              sub="Alternating every 0.45 s"
            />
          ) : (
            <div className="pane empty">
              <p className="small muted">Nothing to flicker against at this t.</p>
            </div>
          ))}
      </div>

      <div className="viewer-foot">
        <DisplayNote />
        <span className="kelvin-note">
          Region {bboxLabel}, native resolution. Scroll to zoom, drag to pan.
        </span>
      </div>

      {/* Timeline */}
      <div className="timeline" aria-label="Timeline">
        <div className="tl-controls">
          <button className="btn quiet sm" aria-label="Previous frame" onClick={() => onIndex(Math.max(0, index - 1))}>
            <SkipBack size={16} />
          </button>
          <button className="btn sm" aria-label={playing ? "Pause" : "Play"} onClick={() => setPlaying((p) => !p)}>
            {playing ? <Pause size={16} /> : <Play size={16} />}
          </button>
          <button className="btn quiet sm" aria-label="Next frame" onClick={() => onIndex(Math.min(seq.length - 1, index + 1))}>
            <SkipForward size={16} />
          </button>
          <button className={`btn quiet sm ${loop ? "on" : ""}`} aria-pressed={loop} aria-label="Loop" onClick={() => setLoop((l) => !l)}>
            <Repeat size={16} />
          </button>
          <div className="seg" role="group" aria-label="Playback speed">
            {[0.5, 1, 2].map((s) => (
              <button key={s} aria-pressed={speed === s} onClick={() => setSpeed(s)}>
                {s}×
              </button>
            ))}
          </div>
          <span className="small muted keys">Space play, arrows step</span>
        </div>
        <ol className="tl-track">
          {seq.map((f, i) => (
            <li key={f.key} style={{ left: `${f.t * 100}%` }}>
              <button
                className={`tick ${f.kind} ${i === index ? "current" : ""} ${f.recon && gtMatch(f.recon) ? "has-gt" : ""}`}
                onClick={() => onIndex(i)}
                aria-label={`${f.kind === "observed" ? "Observed" : "Reconstructed"} ${f.label}${f.recon && gtMatch(f.recon) ? ", has a held-back scan" : ""}`}
                aria-current={i === index}
              >
                <span className="tick-mark" />
                <span className="tick-label">{f.kind === "observed" ? f.label.split(" ")[0] : fmtT(f.t)}</span>
              </button>
            </li>
          ))}
        </ol>
        <div className="tl-legend small muted">
          <span>
            <span className="lg obs" /> Observed scan
          </span>
          <span>
            <span className="lg rec" /> Reconstructed frame
          </span>
          <span>
            <span className="lg gt" /> Real scan exists at this t
          </span>
        </div>
      </div>
    </div>
  );
}
