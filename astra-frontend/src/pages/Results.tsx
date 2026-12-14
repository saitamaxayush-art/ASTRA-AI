import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { useResults } from "../api/hooks";
import type { ResultsResponse, ResultSample } from "../api/types";
import { ErrorState, Notice, Skeleton } from "../components/ui";
import { RevealText, Scramble } from "../components/motion";
import { aggregate, fmt, intervalLabel, methodLabel, MOTION_BINS } from "../lib/format";
import "../styles/results.css";

/* Categorical palette, validated for the dark chart surface (#0f1d2b) with the
   dataviz validator: lightness band, chroma floor, CVD and normal-vision
   separation all pass in this legend order. Colour follows the method. */
const SERIES: Record<string, string> = {
  rife_astra: "#d95926",
  linear: "#3987e5",
  farneback: "#199e70",
  raft: "#c98500",
  rife: "#d55181",
};
const ORDER = ["rife_astra", "linear", "farneback", "raft", "rife"];
const OTHER = "#7d8a96";
const colorOf = (m: string) => SERIES[m] ?? OTHER;

type MetricKey = "rmse" | "mae" | "cold_pixel_rmse" | "ssim" | "psnr_db" | "spearman_confidence_error";
const METRICS: { key: MetricKey; label: string; unit: string; better: "lower" | "higher"; digits: number }[] = [
  { key: "rmse", label: "RMSE", unit: "K", better: "lower", digits: 2 },
  { key: "mae", label: "MAE", unit: "K", better: "lower", digits: 2 },
  { key: "cold_pixel_rmse", label: "Cold-pixel RMSE (<235 K)", unit: "K", better: "lower", digits: 2 },
  { key: "ssim", label: "SSIM", unit: "", better: "higher", digits: 3 },
  { key: "psnr_db", label: "PSNR", unit: "dB", better: "higher", digits: 1 },
  { key: "spearman_confidence_error", label: "Confidence vs error (Spearman)", unit: "", better: "lower", digits: 3 },
];

function useInView<T extends Element>() {
  const ref = useRef<T>(null);
  const [inView, setIn] = useState(false);
  useEffect(() => {
    if (!ref.current) return;
    const io = new IntersectionObserver(([e]) => e.isIntersecting && setIn(true), { threshold: 0.25 });
    io.observe(ref.current);
    return () => io.disconnect();
  }, []);
  return { ref, inView };
}

interface Tip {
  x: number;
  y: number;
  lines: string[];
}

function Tooltip({ tip }: { tip: Tip | null }) {
  if (!tip) return null;
  return (
    <div className="tip" style={{ left: tip.x, top: tip.y }} role="status">
      {tip.lines.map((l, i) => (
        <div key={i} className={i === 0 ? "tip-h" : "num"}>
          {l}
        </div>
      ))}
    </div>
  );
}

function Legend({ methods }: { methods: string[] }) {
  return (
    <ul className="legend-row" aria-label="Legend">
      {methods.map((m) => (
        <li key={m}>
          <span className="sw" style={{ background: colorOf(m) }} aria-hidden />
          {methodLabel(m)}
        </li>
      ))}
    </ul>
  );
}

/* ---------- grouped bars by motion bin ---------- */
function BinBars({ data, methods, metric }: { data: ResultsResponse; methods: string[]; metric: (typeof METRICS)[number] }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const [tip, setTip] = useState<Tip | null>(null);
  const bins = MOTION_BINS.filter((b) => methods.some((m) => data.summary_by_method_and_motion_bin[m]?.[b]));
  const W = 760;
  const H = 320;
  const m = { l: 48, r: 12, t: 12, b: 40 };
  const vals = bins.flatMap((b) =>
    methods.map((me) => {
      const s = data.summary_by_method_and_motion_bin[me]?.[b]?.[metric.key];
      return s?.mean == null ? null : s.mean + (s.std ?? 0);
    }),
  );
  const finite = vals.filter((v): v is number => v != null);
  const signed = finite.some((v) => v < 0);
  const yMax = Math.max(...finite.map(Math.abs), 1e-6) * 1.08;
  const yMin = signed ? -yMax : 0;
  const y = (v: number) => m.t + (H - m.t - m.b) * (1 - (v - yMin) / (yMax - yMin));
  const gw = (W - m.l - m.r) / bins.length;
  const bw = Math.min(26, (gw * 0.7) / methods.length - 2);
  const ticks = Array.from({ length: 5 }, (_, i) => yMin + ((yMax - yMin) * i) / 4);

  return (
    <div ref={ref} className={`chart ${inView ? "in" : ""}`}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${metric.label} by motion bin and method`} onMouseLeave={() => setTip(null)}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="grid" />
            <text x={m.l - 8} y={y(t)} className="axis" textAnchor="end" dominantBaseline="middle">
              {t.toFixed(metric.digits > 2 ? 2 : 1)}
            </text>
          </g>
        ))}
        <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} className="base" />
        {bins.map((b, bi) => {
          const gx = m.l + gw * bi + gw / 2;
          const start = gx - (methods.length * (bw + 2)) / 2;
          return (
            <g key={b}>
              <text x={gx} y={H - 14} textAnchor="middle" className="axis-x">
                {b} motion
              </text>
              {methods.map((me, mi) => {
                const s = data.summary_by_method_and_motion_bin[me]?.[b];
                const v = s?.[metric.key]?.mean;
                if (v == null || !s) return null;
                const sd = s[metric.key]?.std ?? 0;
                const x = start + mi * (bw + 2);
                const top = Math.min(y(v), y(0));
                const h = Math.abs(y(v) - y(0));
                return (
                  <g
                    key={me}
                    className="bar-g"
                    style={{ transitionDelay: `${bi * 90 + mi * 40}ms` }}
                    onMouseMove={(e) => {
                      const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                      setTip({
                        x: e.clientX - r.left + 12,
                        y: e.clientY - r.top - 12,
                        lines: [`${methodLabel(me)}, ${b}`, `${metric.label}: ${fmt(v, metric.digits)}${metric.unit ? " " + metric.unit : ""}`, `± ${fmt(sd, metric.digits)} (std), n = ${s.n}`],
                      });
                    }}
                  >
                    <rect x={x - 1} y={m.t} width={bw + 2} height={H - m.t - m.b} fill="transparent" />
                    <path
                      className="bar"
                      d={roundedBar(x, top, bw, h, v >= 0)}
                      fill={colorOf(me)}
                      style={{ transformOrigin: `${x}px ${y(0)}px` }}
                    />
                    <line className="whisker" x1={x + bw / 2} x2={x + bw / 2} y1={y(v - sd)} y2={y(v + sd)} />
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}

function roundedBar(x: number, y: number, w: number, h: number, up: boolean) {
  const r = Math.min(4, w / 2, h);
  if (up)
    return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
  return `M${x},${y} V${y + h - r} Q${x},${y + h} ${x + r},${y + h} H${x + w - r} Q${x + w},${y + h} ${x + w},${y + h - r} V${y} Z`;
}

/* ---------- error by scan gap (client-side grouping of samples) ---------- */
function GapLines({ samples, methods, metric }: { samples: ResultSample[]; methods: string[]; metric: (typeof METRICS)[number] }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const [tip, setTip] = useState<Tip | null>(null);
  const intervals = Array.from(new Set(samples.map((s) => s.interval))).sort((a, b) => parseInt(a) - parseInt(b));
  const series = methods.map((me) => ({
    me,
    pts: intervals.map((iv) => {
      const sub = samples.filter((s) => s.method === me && s.interval === iv);
      const vals = sub.map((s) => s[metric.key]).filter((v): v is number => v != null);
      return { iv, n: sub.length, v: vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null };
    }),
  }));
  const all = series.flatMap((s) => s.pts.map((p) => p.v)).filter((v): v is number => v != null);
  if (intervals.length < 2 || all.length === 0) return null;
  const W = 760;
  const H = 300;
  const m = { l: 48, r: 150, t: 14, b: 36 };
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const pad = (hi - lo) * 0.12 || 1;
  const y = (v: number) => m.t + (H - m.t - m.b) * (1 - (v - (lo - pad)) / (hi + pad - (lo - pad)));
  const x = (i: number) => m.l + ((W - m.l - m.r) * i) / (intervals.length - 1);
  const ticks = Array.from({ length: 4 }, (_, i) => lo - pad + ((hi - lo + 2 * pad) * i) / 3);
  return (
    <div ref={ref} className={`chart ${inView ? "in" : ""}`}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${metric.label} by gap between scans`} onMouseLeave={() => setTip(null)}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="grid" />
            <text x={m.l - 8} y={y(t)} className="axis" textAnchor="end" dominantBaseline="middle">
              {t.toFixed(metric.digits > 2 ? 2 : 1)}
            </text>
          </g>
        ))}
        {intervals.map((iv, i) => (
          <text key={iv} x={x(i)} y={H - 12} textAnchor="middle" className="axis-x">
            {intervalLabel(iv)} gap
          </text>
        ))}
        {series.map(({ me, pts }) => {
          const d = pts
            .map((p, i) => (p.v == null ? null : `${x(i)},${y(p.v)}`))
            .filter(Boolean)
            .join(" L");
          const last = [...pts].reverse().find((p) => p.v != null);
          return (
            <g key={me}>
              <path d={`M${d}`} className="line" stroke={colorOf(me)} pathLength={1} />
              {pts.map(
                (p, i) =>
                  p.v != null && (
                    <g
                      key={p.iv}
                      onMouseMove={(e) => {
                        const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                        setTip({
                          x: e.clientX - r.left + 12,
                          y: e.clientY - r.top - 12,
                          lines: [`${methodLabel(me)}, ${intervalLabel(p.iv)} gap`, `${metric.label}: ${fmt(p.v, metric.digits)}${metric.unit ? " " + metric.unit : ""}`, `n = ${p.n} samples`],
                        });
                      }}
                    >
                      <circle cx={x(i)} cy={y(p.v)} r={12} fill="transparent" />
                      <circle cx={x(i)} cy={y(p.v)} r={4.5} fill={colorOf(me)} className="dot" />
                    </g>
                  ),
              )}
              {last && last.v != null && (
                <text x={x(intervals.length - 1) + 10} y={y(last.v)} className="direct" dominantBaseline="middle">
                  {methodLabel(me).split(" (")[0]}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}

/* ---------- per-sample scatter: motion vs error ---------- */
function MotionScatter({ samples, methods, metric }: { samples: ResultSample[]; methods: string[]; metric: (typeof METRICS)[number] }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const [tip, setTip] = useState<Tip | null>(null);
  const pts = samples.filter((s) => methods.includes(s.method) && s[metric.key] != null);
  if (pts.length < 10) return null;
  const W = 760;
  const H = 320;
  const m = { l: 48, r: 14, t: 12, b: 40 };
  const xs = pts.map((p) => p.motion_mag_px);
  const ys = pts.map((p) => p[metric.key] as number);
  const xMax = Math.max(...xs) * 1.05;
  const yLo = Math.min(0, Math.min(...ys));
  const yHi = Math.max(...ys) * 1.05;
  const x = (v: number) => m.l + (W - m.l - m.r) * (v / xMax);
  const y = (v: number) => m.t + (H - m.t - m.b) * (1 - (v - yLo) / (yHi - yLo));
  return (
    <div ref={ref} className={`chart ${inView ? "in" : ""}`}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${metric.label} per sample against motion magnitude`} onMouseLeave={() => setTip(null)}>
        {[5, 12].map((b) => (
          <g key={b}>
            <line x1={x(b)} x2={x(b)} y1={m.t} y2={H - m.b} className="bin-line" />
            <text x={x(b) + 4} y={m.t + 10} className="axis">
              {b} px
            </text>
          </g>
        ))}
        {Array.from({ length: 4 }, (_, i) => yLo + ((yHi - yLo) * i) / 3).map((t) => (
          <g key={t}>
            <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="grid" />
            <text x={m.l - 8} y={y(t)} className="axis" textAnchor="end" dominantBaseline="middle">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        <text x={(W + m.l) / 2} y={H - 8} textAnchor="middle" className="axis-x">
          Mean motion between T0 and T1 (px)
        </text>
        {pts.map((p, i) => (
          <circle
            key={i}
            cx={x(p.motion_mag_px)}
            cy={y(p[metric.key] as number)}
            r={4}
            fill={colorOf(p.method)}
            className="sdot"
            style={{ transitionDelay: `${Math.min(i, 400) * 2}ms` }}
            onMouseMove={(e) => {
              const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
              setTip({
                x: e.clientX - r.left + 12,
                y: e.clientY - r.top - 12,
                lines: [
                  methodLabel(p.method),
                  `${p.scene_id.slice(0, 10)}, crop ${p.crop_index}, ${intervalLabel(p.interval)}`,
                  `motion ${p.motion_mag_px.toFixed(1)} px, ${metric.label} ${fmt(p[metric.key] as number, metric.digits)}`,
                ],
              });
            }}
          />
        ))}
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}

export default function Results() {
  const { data, error, isLoading, refetch } = useResults();
  const [metricKey, setMetricKey] = useState<MetricKey>("rmse");
  const metric = METRICS.find((m) => m.key === metricKey)!;
  const methods = useMemo(() => {
    if (!data) return [];
    const have = Object.keys(data.summary_by_method_and_motion_bin);
    return [...ORDER.filter((m) => have.includes(m)), ...have.filter((m) => !ORDER.includes(m))];
  }, [data]);
  const [scatterMethods, setScatterMethods] = useState<string[]>(["rife_astra", "linear"]);

  const overall = useMemo(() => {
    if (!data) return [];
    return methods.map((me) => ({ me, agg: aggregate(data.samples.filter((s) => s.method === me)) }));
  }, [data, methods]);

  const samplesComplete = !!data && data.samples.length >= data.total_samples * 0.9;

  return (
    <div className="page results-page">
      <div className="wrap">
        <header className="res-head">
          <Scramble as="span" className="hud" text="[ RESULTS ] TEST SPLIT, KELVIN" />
          <RevealText as="h1" className="display h1" text="Results" />
          <p className="lede" data-reveal>
            How close each method gets to scans it never saw, measured in Kelvin at native resolution on 512 by 512 crops
            from days kept out of training.
          </p>
        </header>

        {isLoading && (
          <div className="stack">
            <Skeleton h={40} w="50%" />
            <Skeleton h={320} />
          </div>
        )}
        {!!error &&
          ((error as { status?: number }).status === 404 ? (
            <Notice title="Results not available yet">
              <p>The backend has no saved evaluation file (eval_test_final.json, eval_test.json or eval_val.json).</p>
            </Notice>
          ) : (
            <ErrorState error={error} what="the evaluation results" onRetry={() => refetch()} />
          ))}

        {data && (
          <>
            <dl className="facts">
              <div>
                <dt>Split</dt>
                <dd>
                  {data.split}
                  {data.final ? ", final run" : ""}
                </dd>
              </div>
              <div>
                <dt>Samples</dt>
                <dd className="num">{data.total_samples}</dd>
              </div>
              <div>
                <dt>Units</dt>
                <dd>
                  {data.units}, range {data.data_range_kelvin} K (170-340 K)
                </dd>
              </div>
              <div>
                <dt>Seed</dt>
                <dd className="num">{data.seed}</dd>
              </div>
              <div>
                <dt>Created</dt>
                <dd>{new Date(data.created_at).toLocaleString()}</dd>
              </div>
            </dl>
            {(data.split !== "test" || !data.final) && (
              <Notice title="Not the final test run">
                <p>
                  These numbers come from the {data.split} split{data.final ? "" : " and are not marked final"}. Treat
                  them as provisional.
                </p>
              </Notice>
            )}
            {!samplesComplete && (
              <Notice title="Partial sample list">
                <p>
                  The response holds {data.samples.length} of {data.total_samples} samples, so the gap and per-sample
                  charts are hidden. The motion-bin summary below is complete.
                </p>
              </Notice>
            )}

            <div className="metric-bar" role="group" aria-label="Metric">
              {METRICS.map((m) => (
                <button key={m.key} aria-pressed={m.key === metricKey} onClick={() => setMetricKey(m.key)}>
                  {m.label}
                </button>
              ))}
            </div>

            <section className="res-section" aria-labelledby="bins-h">
              <div className="sec-head">
                <h2 id="bins-h" className="h3">
                  {metric.label} by motion size
                </h2>
                <p className="small muted">
                  Mean ± standard deviation across samples. {metric.better === "lower" ? "Lower" : "Higher"} is better
                  {metric.key === "spearman_confidence_error" ? " (more negative: confidence tracks error)" : ""}. Motion is
                  the mean optical-flow magnitude between T0 and T1.
                </p>
              </div>
              <Legend methods={methods} />
              <BinBars data={data} methods={methods} metric={metric} />
            </section>

            {samplesComplete && (
              <section className="res-section" aria-labelledby="gap-h">
                <div className="sec-head">
                  <h2 id="gap-h" className="h3">
                    {metric.label} by gap between scans
                  </h2>
                  <p className="small muted">
                    Grouped in the browser from the per-sample list. Read each gap on its own: pooled numbers mix short
                    and long gaps.
                  </p>
                </div>
                <Legend methods={methods} />
                <GapLines samples={data.samples} methods={methods} metric={metric} />
              </section>
            )}

            {samplesComplete && (
              <section className="res-section" aria-labelledby="sc-h">
                <div className="sec-head">
                  <h2 id="sc-h" className="h3">
                    Every sample, against motion
                  </h2>
                  <p className="small muted">Dashed lines mark the 5 px and 12 px bin edges.</p>
                </div>
                <div className="chips" role="group" aria-label="Methods in scatter">
                  {methods.map((me) => (
                    <button
                      key={me}
                      aria-pressed={scatterMethods.includes(me)}
                      onClick={() =>
                        setScatterMethods((s) => (s.includes(me) ? s.filter((x) => x !== me) : [...s, me]))
                      }
                    >
                      <span className="sw" style={{ background: colorOf(me) }} aria-hidden /> {methodLabel(me)}
                    </button>
                  ))}
                </div>
                <MotionScatter samples={data.samples} methods={scatterMethods} metric={metric} />
              </section>
            )}

            <section className="res-section" aria-labelledby="tbl-h">
              <h2 id="tbl-h" className="h3">
                Table view
              </h2>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr>
                      <th>Method</th>
                      {MOTION_BINS.map((b) => (
                        <th key={b}>
                          {b} <span className="muted">(n)</span>
                        </th>
                      ))}
                      {samplesComplete && <th>All samples</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {methods.map((me) => {
                      const ag = overall.find((o) => o.me === me)?.agg;
                      const aggKey = { rmse: "rmse", mae: "mae", cold_pixel_rmse: "cold", ssim: "ssim", psnr_db: "psnr", spearman_confidence_error: null }[metricKey] as keyof typeof ag | null;
                      return (
                        <tr key={me}>
                          <td>
                            <span className="sw" style={{ background: colorOf(me) }} aria-hidden /> {methodLabel(me)}
                          </td>
                          {MOTION_BINS.map((b) => {
                            const s = data.summary_by_method_and_motion_bin[me]?.[b];
                            return (
                              <td key={b} className="num">
                                {s ? `${fmt(s[metricKey]?.mean, metric.digits)} ± ${fmt(s[metricKey]?.std, metric.digits)} (${s.n})` : "n/a"}
                              </td>
                            );
                          })}
                          {samplesComplete && (
                            <td className="num">{ag && aggKey ? fmt(ag[aggKey] as number | null, metric.digits) : "n/a"}</td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="small muted">Units: {metric.unit || "unitless"}. Values exactly as returned by the backend.</p>
            </section>

            <section className="res-section two" aria-labelledby="lim-h">
              <div>
                <h2 id="lim-h" className="h3">
                  Limits of this evaluation
                </h2>
                <ul className="limits">
                  <li>One satellite (GOES-16), one band (ABI Channel 13, 10.35 µm).</li>
                  <li>45 days in total: 31 for training, 7 for validation, 7 for test, split by date.</li>
                  <li>512 by 512 native crops and gaps of 20 to 60 minutes only.</li>
                  <li>The fine-tuned model's checkpoint was chosen on the validation days.</li>
                  <li>The confidence map is a flow-consistency heuristic, not a calibrated uncertainty.</li>
                  <li>No training curves or paired significance tests are returned by the API, so none are shown.</li>
                </ul>
              </div>
              {data.provenance && (
                <div>
                  <h2 className="h3">Provenance</h2>
                  <dl className="prov-list">
                    {data.provenance.python && (
                      <>
                        <dt>Python</dt>
                        <dd className="num">{data.provenance.python}</dd>
                      </>
                    )}
                    {data.provenance.git_commit && (
                      <>
                        <dt>Commit</dt>
                        <dd className="num">
                          {data.provenance.git_commit.slice(0, 10)}
                          {data.provenance.git_dirty ? " (uncommitted changes)" : ""}
                        </dd>
                      </>
                    )}
                    {Object.entries(data.provenance.packages ?? {}).map(([k, v]) => (
                      <span key={k} className="contents">
                        <dt>{k}</dt>
                        <dd className="num">{v}</dd>
                      </span>
                    ))}
                  </dl>
                </div>
              )}
            </section>
            <p className="small muted">
              Want to see a single case? Open the <Link to="/studio">Studio</Link> and score any crop yourself.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
