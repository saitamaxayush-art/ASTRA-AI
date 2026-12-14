import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { api } from "../api/client";
import { SAMPLE } from "../sample/sample";
import { useDataMode, useDemoScenes, useMethods, useReducedMotion } from "../api/hooks";
import type { DemoScene, ReconResult } from "../api/types";
import { Ribbons } from "../components/Ribbons";
import { Bracket, CountUp, RevealText, Scramble } from "../components/motion";
import { DisplayNote, ErrorState, FrameBadge, FrameImg, Skeleton } from "../components/ui";
import { fmt, fmtT, gtMatch, methodLabel, minutesBetween, utcDate, utcTime, FULL_DISK } from "../lib/format";
import "../styles/demo.css";

function SceneCard({ s, active, onPick, live, index }: { s: DemoScene; active: boolean; onPick: () => void; live: boolean; index: number }) {
  const [y0, x0, y1, x1] = s.bbox;
  const pct = (v: number) => `${(v / FULL_DISK) * 100}%`;
  return (
    <button className={`demo-card ${active ? "on" : ""}`} onClick={onPick} aria-pressed={active} data-reveal style={{ transitionDelay: `${index * 90}ms` }}>
      <span className="dc-disk">
        {live && <img src={api.previewUrl(s.scene_id, s.t0_scan, 256)} alt="" loading="lazy" onError={(e) => (e.currentTarget.style.visibility = "hidden")} />}
        <span className="dc-box" style={{ top: pct(y0), left: pct(x0), height: pct(y1 - y0), width: pct(x1 - x0) }} />
      </span>
      <span className="dc-meta">
        <span className="dc-cat">{s.scene_category}</span>
        <span className="small">{utcDate(`${s.scene_id.slice(0, 10)}T00:00:00Z`)}</span>
        <span className="small muted">
          {Number.isFinite(s.mean_motion_px) ? <>Mean motion <span className="num">{fmt(s.mean_motion_px, 1)} px</span>, </> : null}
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
  const [speed, setSpeed] = useState(1);
  const [swipe, setSwipe] = useState(50);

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
    () => (demo.data?.methods ?? []).filter((m) => ready.size === 0 || ready.has(m)).filter((m) => !isSample || SAMPLE.methods.includes(m)),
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
    const withImage = (m: string) => !recon.data || recon.data.results.some((r) => r.method === m && !!r.image);
    if (methods.includes(method) && withImage(method)) return;
    setMethod((methods.includes("rife_astra") && withImage("rife_astra") && "rife_astra") || methods.find(withImage) || methods[0]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [methods, recon.data]);

  const seq = useMemo(() => {
    if (!region.data || !recon.data) return [];
    const recs = recon.data.results.filter((r) => r.method === method).sort((a, b) => a.t - b.t);
    return [
      { kind: "observed" as const, label: "T0", time: region.data.t0.timestamp_start, image: region.data.t0.image, t: 0, r: null as ReconResult | null },
      ...recs.map((r) => ({ kind: "reconstructed" as const, label: `t = ${fmtT(r.t)}`, time: "", image: r.image, t: r.t, r })),
      { kind: "observed" as const, label: "T1", time: region.data.t1.timestamp_start, image: region.data.t1.image, t: 1, r: null as ReconResult | null },
    ];
  }, [region.data, recon.data, method]);

  useEffect(() => setFrame(0), [pick, method]);
  useEffect(() => {
    if (!playing || seq.length < 2) return;
    const id = setInterval(() => setFrame((f) => (f + 1) % seq.length), 1100 / speed);
    return () => clearInterval(id);
  }, [playing, seq.length, speed]);

  const cur = seq[frame];
  const gt = useMemo(() => {
    if (!cur?.r || !region.data) return null;
    const m = gtMatch(cur.r);
    return m ? region.data.ground_truths.find((g) => g.scene_scan_index === m.scene_scan_index) ?? null : null;
  }, [cur, region.data]);

  // RMSE of every method at the current t (only where a real scan exists).
  const rankAtT = useMemo(() => {
    if (!cur?.r || !recon.data) return [] as { m: string; rmse: number | null }[];
    return methods.map((m) => ({
      m,
      rmse: recon.data!.results.find((r) => r.method === m && Math.abs(r.t - cur.t) < 1e-4)?.metrics?.rmse ?? null,
    }));
  }, [cur, recon.data, methods]);
  const bestRmse = Math.min(...rankAtT.map((r) => r.rmse ?? Infinity));

  const minutes = region.data ? minutesBetween(region.data.t0.timestamp_start, region.data.t1.timestamp_start) : null;
  const clock = cur && region.data ? (cur.time || new Date(new Date(region.data.t0.timestamp_start).getTime() + cur.t * (minutes ?? 0) * 60000).toISOString()) : null;
  const studioLink = scene
    ? `/studio?scene=${encodeURIComponent(scene.scene_id)}&t0=${scene.t0_scan}&t1=${scene.t1_scan}&bbox=${scene.bbox.join(",")}&methods=${methods.join(",")}&run=1`
    : "/studio";

  return (
    <div className="page demo-page">
      <Ribbons reduced={reduced} />
      <div className="wrap demo-wrap">
        <header className="demo-head">
          <Scramble as="span" className="hud" text="[ DEMO ] CACHED SCENES" />
          <RevealText as="h1" className="display h1" text="Watch the gap fill in" />
          <p className="lede" data-reveal>
            Pick a crop, press play, and watch two real scans become a sequence. Reconstructed frames are orange, real
            scans are blue, and wherever a real scan exists you can swipe between it and the model.
          </p>
          <p className="demo-flag" data-reveal>
            <span className="badge neutral">CACHED, ILLUSTRATIVE</span>
            <span className="small muted">{demo.data?.note ?? "illustrative, not an evaluation"}. See Results for measured performance.</span>
          </p>
        </header>

        {demo.isLoading && <Skeleton h={140} />}
        {!!demo.error && <ErrorState error={demo.error} what="the demo scenes" onRetry={() => demo.refetch()} />}

        {demo.data && isSample && (
          <div className="sample-chip" role="status" title="No backend found, so this shows the one demo crop recorded from it.">
            <span className="badge neutral">SAMPLE</span>
            <span className="hud">One recorded crop, 3 methods: linear, Farneback, ASTRA</span>
          </div>
        )}

        {demo.data && (
          <div className="demo-cards" role="group" aria-label="Demo scenes">
            {demoScenes.map((s, i) => (
              <SceneCard key={s.scene_id + i} s={s} active={i === pick} onPick={() => setPick(i)} live={mode === "live"} index={i} />
            ))}
          </div>
        )}

        {scene && (
          <section className="cine" aria-label="Demo playback">
            {(region.isLoading || recon.isLoading) && <Skeleton h={520} />}
            {(!!region.error || !!recon.error) && <ErrorState error={region.error ?? recon.error} what="this demo scene" />}

            {cur && (
              <div className="cine-grid">
                <div className="cine-main frame-panel">
                  <div className="cine-hud">
                    <FrameBadge kind={cur.kind} />
                    <span className="hud">
                      {cur.r ? `${methodLabel(method)}, ${cur.label}` : cur.label}
                      {clock ? `, ${utcTime(clock)}` : ""}
                    </span>
                    <span className="hud right">
                      {frame + 1} / {seq.length}
                    </span>
                  </div>
                  <div className={`cine-stage ${cur.kind}`}>
                    <div className="layer" key={`${method}-${frame}`}>
                      <FrameImg src={cur.image} alt={`${cur.kind} frame ${cur.label}`} />
                    </div>
                    {gt && (
                      <div className="layer over" style={{ clipPath: `inset(0 0 0 ${swipe}%)` }}>
                        <FrameImg src={gt.image} alt={`Real scan at ${utcTime(gt.timestamp_start)}`} />
                      </div>
                    )}
                    {gt && (
                      <>
                        <span className="swipe-rule" style={{ left: `${swipe}%` }} aria-hidden>
                          <span className="tag left">
                            <FrameBadge kind="reconstructed" />
                          </span>
                          <span className="tag right">
                            <FrameBadge kind="observed" />
                          </span>
                        </span>
                        <input
                          className="swipe-input"
                          type="range"
                          min={2}
                          max={98}
                          value={swipe}
                          onChange={(e) => setSwipe(Number(e.target.value))}
                          aria-label="Swipe between the reconstruction (left) and the real scan (right)"
                        />
                      </>
                    )}
                    <span className="corner tl" aria-hidden />
                    <span className="corner br" aria-hidden />
                  </div>

                  <div className="transport">
                    <button className="btn sm" onClick={() => setPlaying((p) => !p)} aria-label={playing ? "Pause" : "Play"}>
                      {playing ? <Pause size={14} /> : <Play size={14} />}
                    </button>
                    <div className="seg" role="group" aria-label="Speed">
                      {[0.5, 1, 2].map((s) => (
                        <button key={s} aria-pressed={speed === s} onClick={() => setSpeed(s)}>
                          {s}×
                        </button>
                      ))}
                    </div>
                    <ol className="ticks" aria-label="Frames">
                      {seq.map((f, i) => (
                        <li key={i} style={{ left: `${f.t * 100}%` }}>
                          <button
                            className={`${f.kind} ${i === frame ? "cur" : ""}`}
                            onClick={() => {
                              setFrame(i);
                              setPlaying(false);
                            }}
                            aria-label={`${f.kind} ${f.label}`}
                          >
                            <span className="mark" />
                            <span className="hud">{f.kind === "observed" ? f.label : fmtT(f.t)}</span>
                          </button>
                        </li>
                      ))}
                    </ol>
                  </div>
                </div>

                <aside className="cine-side">
                  <div className="frame-panel side-block">
                    <h2 className="hud">Method</h2>
                    <ul className="m-pick">
                      {methods.map((m) => {
                        const rm = rankAtT.find((r) => r.m === m)?.rmse ?? null;
                        const has = recon.data?.results.some((r) => r.method === m && !!r.image);
                        return (
                          <li key={m}>
                            <button className={m === method ? "on" : ""} onClick={() => setMethod(m)} aria-pressed={m === method} disabled={!has}>
                              <span>{methodLabel(m).split(" (")[0]}</span>
                              <span className="num small">{!has ? "no image" : rm == null ? "" : `${fmt(rm)} K`}</span>
                              {rm != null && rm === bestRmse && <span className="badge okb">best here</span>}
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  </div>

                  <div className="frame-panel side-block">
                    <h2 className="hud">Score at this moment</h2>
                    {cur.r?.metrics?.rmse != null ? (
                      <dl className="score">
                        <div>
                          <dt className="hud">RMSE</dt>
                          <dd>
                            <CountUp key={`${method}-${frame}-r`} value={cur.r.metrics.rmse} duration={700} /> <small>K</small>
                          </dd>
                        </div>
                        <div>
                          <dt className="hud">MAE</dt>
                          <dd className="sm">{fmt(cur.r.metrics.mae)} K</dd>
                        </div>
                        <div>
                          <dt className="hud">SSIM</dt>
                          <dd className="sm">{fmt(cur.r.metrics.ssim, 3)}</dd>
                        </div>
                      </dl>
                    ) : (
                      <p className="small muted" style={{ margin: 0 }}>
                        {cur.r ? "No real scan was taken at this t, so there is nothing to score against." : "This is a real scan. Step to a reconstructed frame to see its score."}
                      </p>
                    )}
                    {cur.r?.cached && <p className="hud" style={{ margin: "0.8rem 0 0" }}>Served from cache</p>}
                  </div>

                  <Bracket
                    lines={[
                      region.data ? `${utcDate(region.data.t0.timestamp_start)}, ${minutes} min gap` : "",
                      `${region.data?.bbox_size[1] ?? ""} × ${region.data?.bbox_size[0] ?? ""} px, native, Kelvin`,
                      <DisplayNote key="d" />,
                    ]}
                  />
                  <Link to={studioLink} className="btn-bracket">
                    Open this crop in the Studio
                  </Link>
                </aside>
              </div>
            )}

            {seq.length > 0 && (
              <ol className="strip">
                {seq.map((f, i) => (
                  <li key={i}>
                    <button
                      className={`${f.kind} ${i === frame ? "cur" : ""}`}
                      onClick={() => {
                        setFrame(i);
                        setPlaying(false);
                      }}
                      aria-label={`${f.kind} ${f.label}`}
                    >
                      <FrameImg src={f.image} alt="" />
                      <span className="hud">{f.label}</span>
                    </button>
                  </li>
                ))}
              </ol>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
