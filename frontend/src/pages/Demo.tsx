import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { api } from "../api/client";
import { SAMPLE } from "../sample/sample";
import { useDataMode, useDemoScenes, useMethods, useReducedMotion } from "../api/hooks";
import type { DemoScene } from "../api/types";
import { Ribbons } from "../components/Ribbons";
import { DisplayNote, ErrorState, FrameBadge, FrameImg, Skeleton } from "../components/ui";
import { fmt, fmtT, gtMatch, methodLabel, utcTime, utcDate, FULL_DISK } from "../lib/format";
import "../styles/demo.css";

function SceneCard({ s, active, onPick, live }: { s: DemoScene; active: boolean; onPick: () => void; live: boolean }) {
  const [y0, x0, y1, x1] = s.bbox;
  const pct = (v: number) => `${(v / FULL_DISK) * 100}%`;
  return (
    <button className={`demo-card ${active ? "on" : ""}`} onClick={onPick} aria-pressed={active}>
      <span className="dc-disk">
        {live && <img src={api.previewUrl(s.scene_id, s.t0_scan, 256)} alt="" loading="lazy" onError={(e) => (e.currentTarget.style.visibility = "hidden")} />}
        <span className="dc-box" style={{ top: pct(y0), left: pct(x0), height: pct(y1 - y0), width: pct(x1 - x0) }} />
      </span>
      <span className="dc-meta">
        <span className="dc-cat">{s.scene_category}</span>
        <span className="small">{utcDate(`${s.scene_id.slice(0, 10)}T00:00:00Z`)}</span>
        <span className="small muted">
          {Number.isFinite(s.mean_motion_px) ? (
            <>
              Mean motion <span className="num">{fmt(s.mean_motion_px, 1)} px</span>,{" "}
            </>
          ) : null}
          {x1 - x0} × {y1 - y0} px crop
        </span>
      </span>
    </button>
  );
}

export default function Demo() {
  const reduced = useReducedMotion();
  const mode = useDataMode();
  const demo = useDemoScenes();
  const methodsQ = useMethods();
  const [pick, setPick] = useState(0);
  const [method, setMethod] = useState<string>("");
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(!reduced);

  // Sample mode: the recording covers one request, so the demo is that one
  // recorded crop (never a different scene with the same pictures).
  const isSample = mode === "sample";
  const demoScenes: DemoScene[] = useMemo(() => {
    const all = demo.data?.scenes ?? [];
    if (!isSample) return all;
    return [
      {
        scene_category: "recorded",
        scene_id: SAMPLE.sceneId,
        t0_scan: SAMPLE.t0,
        t1_scan: SAMPLE.t1,
        bbox: SAMPLE.bbox,
        mean_motion_px: Number.NaN, // the demo list's motion value belongs to a different crop
        note: "recorded from the backend",
      },
    ];
  }, [demo.data, isSample]);
  const scene = demoScenes[pick] ?? null;
  const ready = useMemo(() => new Set((methodsQ.data?.methods ?? []).filter((m) => m.status === "ready").map((m) => m.id)), [methodsQ.data]);
  const methods = useMemo(
    () =>
      (demo.data?.methods ?? [])
        .filter((m) => ready.size === 0 || ready.has(m))
        .filter((m) => !isSample || SAMPLE.methods.includes(m)),
    [demo.data, ready, isSample],
  );



  const region = useQuery({
    queryKey: ["demo-region", scene?.scene_id, scene?.bbox?.join(",")],
    queryFn: () => api.region({ scene_id: scene!.scene_id, t0_scan: scene!.t0_scan, t1_scan: scene!.t1_scan, bbox: scene!.bbox }),
    enabled: !!scene,
    staleTime: Infinity,
    retry: false,
  });
  const recon = useQuery({
    queryKey: ["demo-recon", scene?.scene_id, scene?.bbox?.join(","), methods.join(",")],
    queryFn: () =>
      api.reconstruct({
        scene_id: scene!.scene_id,
        t0_scan: scene!.t0_scan,
        t1_scan: scene!.t1_scan,
        bbox: scene!.bbox,
        methods,
        t_values: isSample ? SAMPLE.tValues : demo.data!.t_values,
      }),
    enabled: !!scene && methods.length > 0,
    staleTime: Infinity,
    retry: false,
  });

  useEffect(() => {
    if (!methods.length) return;
    if (methods.includes(method) && (!recon.data || recon.data.results.some((r) => r.method === method && r.image))) return;
    const withImage = (m: string) => !recon.data || recon.data.results.some((r) => r.method === m && !!r.image);
    setMethod((methods.includes("rife_astra") && withImage("rife_astra") && "rife_astra") || methods.find(withImage) || methods[0]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [methods, recon.data]);

  const seq = useMemo(() => {
    if (!region.data || !recon.data) return [];
    const recs = recon.data.results.filter((r) => r.method === method).sort((a, b) => a.t - b.t);
    return [
      { kind: "observed" as const, label: `T0, ${utcTime(region.data.t0.timestamp_start)}`, image: region.data.t0.image, t: 0, r: null },
      ...recs.map((r) => ({ kind: "reconstructed" as const, label: `t = ${fmtT(r.t)}`, image: r.image, t: r.t, r })),
      { kind: "observed" as const, label: `T1, ${utcTime(region.data.t1.timestamp_start)}`, image: region.data.t1.image, t: 1, r: null },
    ];
  }, [region.data, recon.data, method]);

  useEffect(() => setFrame(0), [pick, method]);
  useEffect(() => {
    if (!playing || seq.length < 2) return;
    const id = setInterval(() => setFrame((f) => (f + 1) % seq.length), 900);
    return () => clearInterval(id);
  }, [playing, seq.length]);

  const cur = seq[frame];
  const gt = cur?.r && region.data ? (() => {
    const m = gtMatch(cur.r);
    return m ? region.data.ground_truths.find((g) => g.scene_scan_index === m.scene_scan_index) ?? null : null;
  })() : null;

  const studioLink = scene
    ? `/studio?scene=${encodeURIComponent(scene.scene_id)}&t0=${scene.t0_scan}&t1=${scene.t1_scan}&bbox=${scene.bbox.join(",")}&methods=${methods.join(",")}&run=1`
    : "/studio";

  return (
    <div className="page demo-page">
      <Ribbons reduced={reduced} />
      <div className="wrap demo-wrap">
        <header className="demo-head">
          <h1 className="display h1">Demo scenes</h1>
          <p className="lede">
            Hand-picked crops, from calm skies to fast-moving weather, with results cached on the backend so they open
            instantly.
          </p>
          <p className="demo-flag">
            <span className="badge neutral">CACHED, ILLUSTRATIVE</span>
            <span className="small muted">{demo.data?.note ?? "illustrative, not an evaluation"}. For measured performance see Results.</span>
          </p>
        </header>

        {demo.isLoading && <Skeleton h={140} />}
        {!!demo.error && <ErrorState error={demo.error} what="the demo scenes" onRetry={() => demo.refetch()} />}

        {demo.data && isSample && (
          <div className="sample-strip" role="status" style={{ marginTop: "1.5rem" }}>
            <span className="badge neutral">SAMPLE</span>
            <p className="small">
              No backend found, so this shows the one demo crop recorded from it. Three methods were recorded:
              linear, Farneback and the ASTRA model.
            </p>
          </div>
        )}
        {demo.data && (
          <div className="demo-cards" role="group" aria-label="Demo scenes">
            {demoScenes.map((s, i) => (
              <SceneCard key={s.scene_id + i} s={s} active={i === pick} onPick={() => setPick(i)} live={mode === "live"} />
            ))}
          </div>
        )}

        {scene && (
          <section className="theatre" aria-label="Demo playback">
            <div className="theatre-bar">
              <div className="seg" role="group" aria-label="Method">
                {methods.map((m) => (
                  <button key={m} aria-pressed={m === method} onClick={() => setMethod(m)}>
                    {methodLabel(m).split(" (")[0]}
                  </button>
                ))}
              </div>
              <button className="btn ghost sm" onClick={() => setPlaying((p) => !p)} aria-label={playing ? "Pause" : "Play"}>
                {playing ? <Pause size={14} /> : <Play size={14} />} {playing ? "Pause" : "Play"}
              </button>
              <Link to={studioLink} className="btn sm">
                Open in Studio
              </Link>
            </div>

            {(region.isLoading || recon.isLoading) && <Skeleton h={420} />}
            {(!!region.error || !!recon.error) && <ErrorState error={region.error ?? recon.error} what="this demo scene" />}

            {cur && (
              <div className="theatre-stage">
                <figure className="t-main">
                  <div className={`t-frame ${cur.kind}`}>
                    <FrameImg key={`${pick}-${method}-${frame}`} src={cur.image} alt={`${cur.kind} frame ${cur.label}`} className="t-img" />
                  </div>
                  <figcaption>
                    <FrameBadge kind={cur.kind} />
                    <span>{cur.r ? `${methodLabel(method)}, ${cur.label}` : cur.label}</span>
                    {cur.r?.cached && <span className="small muted">served from cache</span>}
                  </figcaption>
                </figure>
                <figure className="t-side">
                  <div className="t-frame observed">
                    {gt ? (
                      <FrameImg src={gt.image} alt={`Real scan at ${utcTime(gt.timestamp_start)}`} className="t-img" />
                    ) : (
                      <div className="img-missing">{cur.r ? "No real scan at this t" : "Observed frame, nothing to compare"}</div>
                    )}
                  </div>
                  <figcaption>
                    {gt ? (
                      <>
                        <FrameBadge kind="observed" /> <span>Real scan, {utcTime(gt.timestamp_start)}</span>
                      </>
                    ) : (
                      <span className="small muted">Ground truth appears for reconstructed frames that land on a real scan.</span>
                    )}
                  </figcaption>
                  {cur.r?.metrics?.rmse != null && (
                    <dl className="t-metrics">
                      <div>
                        <dt>RMSE</dt>
                        <dd className="num">{fmt(cur.r.metrics.rmse)} K</dd>
                      </div>
                      <div>
                        <dt>MAE</dt>
                        <dd className="num">{fmt(cur.r.metrics.mae)} K</dd>
                      </div>
                      <div>
                        <dt>SSIM</dt>
                        <dd className="num">{fmt(cur.r.metrics.ssim, 3)}</dd>
                      </div>
                    </dl>
                  )}
                </figure>
              </div>
            )}

            {seq.length > 0 && (
              <ol className="t-strip">
                {seq.map((f, i) => (
                  <li key={i}>
                    <button className={`${f.kind} ${i === frame ? "cur" : ""}`} onClick={() => { setFrame(i); setPlaying(false); }} aria-label={`${f.kind} ${f.label}`}>
                      <FrameImg src={f.image} alt="" />
                      <span className="small">{f.label}</span>
                    </button>
                  </li>
                ))}
              </ol>
            )}
            {recon.data && (
              <p className="small muted">
                <DisplayNote /> Native {recon.data.bbox_size[1]} × {recon.data.bbox_size[0]} px crop in Kelvin.
              </p>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
