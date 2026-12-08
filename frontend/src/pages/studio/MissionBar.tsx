import type { BBox, Scene } from "../../api/types";
import { minutesBetween, utcDate, utcTime } from "../../lib/format";

const STAGES = ["Select", "Run", "Analyse"];

/** One strip that always shows what is selected and where you are in the flow. */
export function MissionBar({
  stage,
  scene,
  t0,
  t1,
  bbox,
  methods,
  frames,
}: {
  stage: 0 | 1 | 2;
  scene: Scene | null;
  t0: number;
  t1: number;
  bbox: BBox | null;
  methods: number;
  frames: number;
}) {
  const a = scene?.scans[t0]?.timestamp_start;
  const b = scene?.scans[t1]?.timestamp_start;
  const items: [string, string][] = [
    ["Scene", a ? utcDate(a) : "none"],
    ["T0 to T1", a && b ? `${utcTime(a).replace(" UTC", "")} to ${utcTime(b).replace(" UTC", "")}` : "none"],
    ["Gap", a && b ? `${minutesBetween(a, b)} min` : "none"],
    ["Crop", bbox ? `${bbox[3] - bbox[1]} × ${bbox[2] - bbox[0]} px` : "none"],
    ["Methods", String(methods)],
    ["Frames", String(frames)],
  ];
  return (
    <div className="mission frame-panel" role="group" aria-label="Current selection">
      <ol className="stages" aria-label="Progress">
        {STAGES.map((s, i) => (
          <li key={s} className={i === stage ? "now" : i < stage ? "done" : ""} aria-current={i === stage ? "step" : undefined}>
            <span className="num">{String(i + 1).padStart(2, "0")}</span>
            {s}
          </li>
        ))}
      </ol>
      <dl className="readout">
        {items.map(([k, v]) => (
          <div key={k}>
            <dt className="hud">{k}</dt>
            <dd className="num" key={v}>
              {v}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
