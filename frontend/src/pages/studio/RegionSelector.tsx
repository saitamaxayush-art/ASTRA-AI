import { useCallback, useEffect, useRef, useState } from "react";
import type { BBox } from "../../api/types";
import { usePreview } from "../../api/hooks";
import { ErrorState, FrameBadge, Skeleton } from "../../components/ui";
import { FULL_DISK, MAX_CROP, UI_MIN_CROP } from "../../lib/format";

const PRESETS = [256, 512, 768, 1024];
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

/** Fits a box inside the full disk and the allowed crop sizes. */
export function normalizeBox(y0: number, x0: number, h: number, w: number): BBox {
  const H = clamp(Math.round(h), UI_MIN_CROP, MAX_CROP);
  const W = clamp(Math.round(w), UI_MIN_CROP, MAX_CROP);
  const Y = clamp(Math.round(y0), 0, FULL_DISK - H);
  const X = clamp(Math.round(x0), 0, FULL_DISK - W);
  return [Y, X, Y + H, X + W];
}

type Drag =
  | { mode: "draw"; sx: number; sy: number }
  | { mode: "move"; dx: number; dy: number; box: BBox }
  | null;

export function RegionSelector({
  sceneId,
  scan,
  scanLabel,
  bbox,
  onChange,
  locked = false,
}: {
  locked?: boolean;
  sceneId: string;
  scan: number;
  scanLabel: string;
  bbox: BBox | null;
  onChange: (b: BBox) => void;
}) {
  const preview = usePreview(sceneId, scan, 1024);
  const frameRef = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<Drag>(null);
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null);

  const toNative = useCallback((clientX: number, clientY: number) => {
    const r = frameRef.current!.getBoundingClientRect();
    return {
      x: clamp(((clientX - r.left) / r.width) * FULL_DISK, 0, FULL_DISK),
      y: clamp(((clientY - r.top) / r.height) * FULL_DISK, 0, FULL_DISK),
    };
  }, []);

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0 || locked) return;
    const p = toNative(e.clientX, e.clientY);
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    if (bbox && p.x >= bbox[1] && p.x <= bbox[3] && p.y >= bbox[0] && p.y <= bbox[2]) {
      setDrag({ mode: "move", dx: p.x - bbox[1], dy: p.y - bbox[0], box: bbox });
    } else {
      setDrag({ mode: "draw", sx: p.x, sy: p.y });
      onChange(normalizeBox(p.y - UI_MIN_CROP / 2, p.x - UI_MIN_CROP / 2, UI_MIN_CROP, UI_MIN_CROP));
    }
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const p = toNative(e.clientX, e.clientY);
    setHover(p);
    if (!drag) return;
    if (drag.mode === "move") {
      const h = drag.box[2] - drag.box[0];
      const w = drag.box[3] - drag.box[1];
      onChange(normalizeBox(p.y - drag.dy, p.x - drag.dx, h, w));
    } else {
      const w = Math.abs(p.x - drag.sx);
      const h = Math.abs(p.y - drag.sy);
      if (Math.max(w, h) < 40) return;
      const W = clamp(w, UI_MIN_CROP, MAX_CROP);
      const H = clamp(h, UI_MIN_CROP, MAX_CROP);
      const x0 = p.x < drag.sx ? drag.sx - W : drag.sx;
      const y0 = p.y < drag.sy ? drag.sy - H : drag.sy;
      onChange(normalizeBox(y0, x0, H, W));
    }
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (!bbox || locked) return;
    const step = e.shiftKey ? 128 : 16;
    const d: Record<string, [number, number]> = {
      ArrowUp: [-step, 0],
      ArrowDown: [step, 0],
      ArrowLeft: [0, -step],
      ArrowRight: [0, step],
    };
    if (!d[e.key]) return;
    e.preventDefault();
    const [dy, dx] = d[e.key];
    onChange(normalizeBox(bbox[0] + dy, bbox[1] + dx, bbox[2] - bbox[0], bbox[3] - bbox[1]));
  };

  // Start with a centred 512 px box so Run is one click away.
  useEffect(() => {
    if (!bbox && !locked) onChange(normalizeBox(FULL_DISK / 2 - 256, FULL_DISK / 2 - 256, 512, 512));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneId]);

  const setSize = (s: number) => {
    const b = bbox ?? [FULL_DISK / 2, FULL_DISK / 2, FULL_DISK / 2, FULL_DISK / 2];
    const cy = (b[0] + b[2]) / 2;
    const cx = (b[1] + b[3]) / 2;
    onChange(normalizeBox(cy - s / 2, cx - s / 2, s, s));
  };

  const pct = (v: number) => `${(v / FULL_DISK) * 100}%`;
  const h = bbox ? bbox[2] - bbox[0] : 0;
  const w = bbox ? bbox[3] - bbox[1] : 0;

  return (
    <div className="region frame-panel">
      <div className="region-head">
        <div className="row">
          <FrameBadge kind="observed" />
          <span className="small">Full disk, {scanLabel}</span>
        </div>
        <span className="kelvin-note">Preview downscaled to 1024 px for selection. Crops run at native resolution.</span>
      </div>
      <div className="disk-frame">
        {preview.isLoading && <Skeleton h="100%" style={{ position: "absolute", inset: 0, borderRadius: "50%" }} />}
        {preview.error ? (
          <div className="disk-error">
            <ErrorState error={preview.error} what="the full-disk preview" onRetry={() => preview.refetch()} />
            <p className="small muted">You can still type a region below.</p>
          </div>
        ) : null}
        <div
          ref={frameRef}
          className={`disk ${drag ? "dragging" : ""}`}
          tabIndex={0}
          role="application"
          aria-label="Full-disk region selector. Drag to draw a box, drag the box to move it, or use the arrow keys (Shift for larger steps)."
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={() => setDrag(null)}
          onPointerLeave={() => setHover(null)}
          onKeyDown={onKey}
        >
          {preview.data && <img src={preview.data} alt={`GOES-16 Band 13 full disk, ${scanLabel}`} draggable={false} />}
          {bbox && (
            <div
              className="box"
              style={{ top: pct(bbox[0]), left: pct(bbox[1]), height: pct(h), width: pct(w) }}
              aria-hidden
            >
              <span className="box-size num">
                {w} × {h} px
              </span>
            </div>
          )}
          <span className="graticule" aria-hidden />
          {hover && !locked && (
            <>
              <span className="xh xh-v" style={{ left: pct(hover.x) }} aria-hidden />
              <span className="xh xh-h" style={{ top: pct(hover.y) }} aria-hidden />
            </>
          )}
          {hover && !drag && (
            <span className="cursor-read num" style={{ left: pct(hover.x), top: pct(hover.y) }} aria-hidden>
              x {Math.round(hover.x)}, y {Math.round(hover.y)}
            </span>
          )}
        </div>
      </div>

      <div className="region-controls">
        <div>
          <span className="label">Box size</span>
          <div className="seg" role="group" aria-label="Square box size presets">
            {PRESETS.map((s) => (
              <button key={s} disabled={locked} aria-pressed={w === s && h === s} onClick={() => setSize(s)}>
                {s}
              </button>
            ))}
          </div>
        </div>
        <div className="coords">
          {(["y0", "x0", "h", "w"] as const).map((k) => {
            const val = !bbox ? "" : k === "y0" ? bbox[0] : k === "x0" ? bbox[1] : k === "h" ? h : w;
            const label = { y0: "Top", x0: "Left", h: "Height", w: "Width" }[k];
            return (
              <label key={k} className="field">
                <span>{label}</span>
                <input
                  disabled={locked}
                  type="number"
                  className="num"
                  value={val}
                  step={16}
                  min={k === "h" || k === "w" ? UI_MIN_CROP : 0}
                  max={k === "h" || k === "w" ? MAX_CROP : FULL_DISK}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (!bbox || Number.isNaN(v)) return;
                    const n = { y0: bbox[0], x0: bbox[1], h, w, [k]: v };
                    onChange(normalizeBox(n.y0, n.x0, n.h, n.w));
                  }}
                />
              </label>
            );
          })}
        </div>
      </div>
      {bbox && (
        <p className="small muted bbox-read">
          bbox <span className="num">[{bbox.join(", ")}]</span> in native 5424 × 5424 pixels (top, left, bottom, right).
        </p>
      )}
    </div>
  );
}
