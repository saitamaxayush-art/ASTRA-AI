import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { useDataMode, useDemoScenes, useMethods, usePreview, useReducedMotion, useResults } from "../api/hooks";
import type { RegionResponse } from "../api/types";
import { FrameBadge, FrameImg, Skeleton, ErrorState } from "../components/ui";
import { Bracket, CountUp, RevealText, Scramble } from "../components/motion";
import { decodeKelvin, rmse, type KelvinImage } from "../sample/compute";
import { fmt, methodLabel, overallFromSummary, utcDate, utcTime, gtMatch, FULL_DISK } from "../lib/format";
import "../styles/home.css";

const HeroSatellite = lazy(() => import("../three/HeroSatellite"));

/* data shared by the sections */
function useHomeData() {
  const demo = useDemoScenes();
  const methods = useMethods();
  const scene = useMemo(() => {
    const s = demo.data?.scenes ?? [];
    return s.find((x) => x.t1_scan - x.t0_scan === 3) ?? s[0] ?? null;
  }, [demo.data]);
  const region = useQuery({
    queryKey: ["home-region", scene?.scene_id, scene?.bbox?.join(",")],
    queryFn: () => api.region({ scene_id: scene!.scene_id, t0_scan: scene!.t0_scan, t1_scan: scene!.t1_scan, bbox: scene!.bbox }),
    enabled: !!scene,
    staleTime: Infinity,
    retry: false,
  });
  const ready = (methods.data?.methods ?? []).filter((m) => m.status === "ready").map((m) => m.id);
  const want = ["linear", "farneback", "rife_astra"].filter((m) => ready.includes(m));
  const tFirst = region.data?.ground_truths[0]?.true_t;
  const recon = useQuery({
    queryKey: ["home-recon", region.data?.scene_id, region.data?.bbox?.join(","), want.join(","), tFirst],
    queryFn: () =>
      api.reconstruct({
        scene_id: region.data!.scene_id,
        t0_scan: region.data!.t0.scene_scan_index,
        t1_scan: region.data!.t1.scene_scan_index,
        bbox: region.data!.bbox,
        methods: want,
        t_values: [+tFirst!.toFixed(6)],
      }),
    enabled: !!region.data && tFirst != null && want.length > 0,
    staleTime: Infinity,
    retry: false,
  });
  return { demo, region, recon };
}

/* 1. hero */
const SPECS = [
  { v: "5424 px", l: "Full-disk scan width" },
  { v: "10 min", l: "Between scans" },
  { v: "10.35 µm", l: "Band 13 infrared" },
  { v: "170-340 K", l: "Kelvin range scored" },
  { v: "45 days", l: "Real data, split by date" },
];

function Hero({ reduced }: { reduced: boolean }) {
  const scroll = useRef(0);
  const ref = useRef<HTMLElement>(null);
  const [gl, setGl] = useState(true);
  useEffect(() => {
    try {
      const c = document.createElement("canvas");
      setGl(!!(c.getContext("webgl2") || c.getContext("webgl")));
    } catch {
      setGl(false);
    }
    const on = () => {
      const h = ref.current?.offsetHeight ?? 1;
      scroll.current = Math.min(1, Math.max(0, window.scrollY / h));
    };
    window.addEventListener("scroll", on, { passive: true });
    return () => window.removeEventListener("scroll", on);
  }, []);

  return (
    <section className="hero" ref={ref} aria-labelledby="hero-h">
      <div className="hero-canvas">
        {gl && (
          <Suspense fallback={null}>
            <HeroSatellite reduced={reduced} scroll={scroll} />
          </Suspense>
        )}
      </div>
      <Bracket
        className="hero-tel"
        lines={[
          <Scramble key="a" text="SATELLITE GOES-16, ABI, 0.0°N 75.2°W" />,
          <Scramble key="b" text="ORBIT 35,786 KM, GEOSTATIONARY" delay={150} />,
          <Scramble key="c" text="BAND 13, 10.35 µM, CLEAN LONGWAVE IR" delay={300} />,
          <Scramble key="d" text="TASK: RECONSTRUCT FRAMES BETWEEN SCANS" delay={450} />,
        ]}
      />
      <div className="hero-copy wrap">
        <span className="hud-tag" data-reveal>
          <span>Project</span>
          <span>ASTRA</span>
        </span>
        <RevealText
          as="h1"
          id="hero-h"
          className="display h1 hero-title"
          text="ASTRA rebuilds the satellite frames between two real scans"
          delay={350}
        />
        <div className="hero-actions" data-reveal style={{ transitionDelay: "1100ms" }}>
          <Link to="/studio" className="btn-bracket">
            Open the Studio
          </Link>
          <Link to="/demo" className="btn ghost">
            Watch a demo scene
          </Link>
        </div>
      </div>
      <ol className="specs wrap">
        {SPECS.map((s, i) => (
          <li key={s.l} data-reveal style={{ transitionDelay: `${i * 70}ms` }}>
            <span className="hud">{String(i + 1).padStart(3, "0")}</span>
            <strong>{s.v}</strong>
            <span className="small muted">{s.l}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

/* 2. the gap: an interactive scrubber over real frames */
interface Decoded {
  t0: KelvinImage;
  t1: KelvinImage;
  gts: { k: KelvinImage; t: number; time: string; image?: string }[];
}

function GapScrubber({ region }: { region: RegionResponse }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [frames, setFrames] = useState<Decoded | null>(null);
  const [t, setT] = useState(0.5);
  const [err, setErr] = useState(false);

  useEffect(() => {
    let alive = true;
    const g = region.ground_truths.filter((x) => x.image && x.true_t != null);
    Promise.all([decodeKelvin(region.t0.image!), decodeKelvin(region.t1.image!), ...g.map((x) => decodeKelvin(x.image!))])
      .then(([a, b, ...rest]) => {
        if (!alive) return;
        setFrames({ t0: a, t1: b, gts: rest.map((k, i) => ({ k, t: g[i].true_t!, time: g[i].timestamp_start, image: g[i].image })) });
        setT(g[0]?.true_t ?? 0.5);
      })
      .catch(() => alive && setErr(true));
    return () => {
      alive = false;
    };
  }, [region]);

  // Draw (1 - t) * T0 + t * T1 in Kelvin straight to the canvas.
  useEffect(() => {
    if (!frames || !canvas.current) return;
    const { t0, t1 } = frames;
    const c = canvas.current;
    c.width = t0.w;
    c.height = t0.h;
    const g = c.getContext("2d")!;
    const img = g.createImageData(t0.w, t0.h);
    for (let i = 0; i < t0.k.length; i++) {
      const k = (1 - t) * t0.k[i] + t * t1.k[i];
      const v = ((340 - k) / 170) * 255;
      const o = i * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = v;
      img.data[o + 3] = 255;
    }
    g.putImageData(img, 0, 0);
  }, [frames, t]);

  const snap = frames?.gts.find((g) => Math.abs(g.t - t) < 0.015) ?? null;
  const score = useMemo(() => {
    if (!frames || !snap) return null;
    const { t0, t1 } = frames;
    const k = new Float32Array(t0.k.length);
    for (let i = 0; i < k.length; i++) k[i] = (1 - snap.t) * t0.k[i] + snap.t * t1.k[i];
    return rmse({ w: t0.w, h: t0.h, k }, snap.k);
  }, [frames, snap]);

  const minutes = Math.round((new Date(region.t1.timestamp_start).getTime() - new Date(region.t0.timestamp_start).getTime()) / 60000);
  const atTime = new Date(new Date(region.t0.timestamp_start).getTime() + t * minutes * 60000).toISOString();

  if (err) return <p className="muted">Could not decode the frames.</p>;
  if (!frames) return <Skeleton h={420} />;

  return (
    <div className="scrubber">
      <div className="scrub-panes">
        <figure className="scrub-pane recon">
          <figcaption>
            <FrameBadge kind="reconstructed" />
            <span className="hud">
              Linear blend, t = {t.toFixed(3)}, {utcTime(atTime)}
            </span>
          </figcaption>
          <div className="scrub-img">
            <canvas ref={canvas} aria-label={`Linear blend of T0 and T1 at t = ${t.toFixed(2)}`} role="img" />
          </div>
        </figure>
        <figure className="scrub-pane obs">
          <figcaption>
            <FrameBadge kind="observed" />
            <span className="hud">{snap ? `Held-back scan, ${utcTime(snap.time)}` : "No scan at this moment"}</span>
          </figcaption>
          <div className="scrub-img">
            {snap ? <FrameImg src={snap.image} alt={`Real scan at ${utcTime(snap.time)}`} /> : <div className="img-missing">Drag to a tick to compare with a real scan</div>}
          </div>
        </figure>
      </div>
      <div className="scrub-track">
        <input
          type="range"
          min={0}
          max={1}
          step={0.001}
          value={t}
          onChange={(e) => {
            const v = Number(e.target.value);
            const near = frames.gts.find((g) => Math.abs(g.t - v) < 0.025);
            setT(near ? near.t : v);
          }}
          aria-label="Time between the two scans"
          style={{ "--p": `${t * 100}%` } as React.CSSProperties}
        />
        <div className="scrub-ticks" aria-hidden>
          <span style={{ left: "0%" }}>T0 {utcTime(region.t0.timestamp_start)}</span>
          {frames.gts.map((g) => (
            <span key={g.t} className="gt" style={{ left: `${g.t * 100}%` }}>
              {utcTime(g.time)}
            </span>
          ))}
          <span style={{ left: "100%" }}>T1 {utcTime(region.t1.timestamp_start)}</span>
        </div>
      </div>
      <div className="scrub-read">
        <span className="hud">
          Crop {region.bbox_size[1]} × {region.bbox_size[0]} px, {utcDate(region.t0.timestamp_start)}, {minutes} min gap
        </span>
        <span className="hud">
          {score != null ? (
            <>
              Blend vs real scan: RMSE <strong className="num">{score.toFixed(2)} K</strong> (in browser, 8-bit display)
            </>
          ) : (
            "Display only: 170-340 K, cold = bright"
          )}
        </span>
      </div>
    </div>
  );
}

/* 3. how it works, lettered list with the full disk */
const STEPS = [
  { k: "A.", t: "Two real scans", d: "Pick two Band 13 scans of the same day, 20 to 60 minutes apart. They are the only input." },
  { k: "B.", t: "A native-resolution crop", d: "Choose a 256 to 1024 pixel region of the 5424 pixel disk. Nothing is downscaled before the model sees it." },
  { k: "C.", t: "Motion, both directions", d: "The fine-tuned RIFE network estimates how the cloud field moved from T0 to T1 and back, then synthesises each missing frame." },
  { k: "D.", t: "Graded in Kelvin", d: "When a real scan exists for the same moment, RMSE, MAE, SSIM and cold-cloud error are computed against it." },
  { k: "E.", t: "Honest uncertainty", d: "A flow-consistency map shows where motion estimates disagree. It is labelled a heuristic, not a calibrated error bar." },
];

function HowItWorks({ region }: { region: RegionResponse | undefined }) {
  const [active, setActive] = useState(0);
  const preview = usePreview(region?.scene_id, region?.t0.scene_scan_index ?? 0, 1024);
  const pct = (v: number) => `${(v / FULL_DISK) * 100}%`;
  return (
    <div className="how">
      <ol className="how-list">
        {STEPS.map((s, i) => (
          <li
            key={s.k}
            className={i === active ? "on" : ""}
            onMouseEnter={() => setActive(i)}
            onFocus={() => setActive(i)}
            tabIndex={0}
            data-reveal
            style={{ transitionDelay: `${i * 60}ms` }}
          >
            <span className="how-k">{s.k}</span>
            <div>
              <h3 className="h3">{s.t}</h3>
              <p className="hud how-d">{s.d}</p>
            </div>
          </li>
        ))}
      </ol>
      <figure className="how-disk" data-reveal>
        <div className={`disk-frame step-${active}`}>
          {preview.data ? <img src={preview.data} alt="GOES-16 Band 13 full disk" /> : <div className="img-missing">Full disk not available</div>}
          {region && (
            <span
              className="disk-box"
              style={{ top: pct(region.bbox[0]), left: pct(region.bbox[1]), width: pct(region.bbox[3] - region.bbox[1]), height: pct(region.bbox[2] - region.bbox[0]) }}
            />
          )}
          <span className="disk-sweep" aria-hidden />
        </div>
        <figcaption>
          <FrameBadge kind="observed" />
          <span className="hud">{region ? `Full disk ${utcDate(region.t0.timestamp_start)} ${utcTime(region.t0.timestamp_start)}, crop marked` : "Full disk"}</span>
        </figcaption>
      </figure>
    </div>
  );
}

/* 4. effectiveness, from the saved test evaluation */
function Effectiveness() {
  const { data, error, isLoading, refetch } = useResults();
  if (isLoading) return <Skeleton h={260} />;
  if (error) return <ErrorState error={error} what="the evaluation results" onRetry={() => refetch()} />;
  if (!data) return null;
  const rows = Object.keys(data.summary_by_method_and_motion_bin)
    .map((m) => ({ m, ...overallFromSummary(data, m) }))
    .filter((r) => r.rmse != null)
    .sort((a, b) => (b.rmse as number) - (a.rmse as number));
  const max = Math.max(...rows.map((r) => r.rmse as number));
  const best = rows[rows.length - 1];
  const linear = rows.find((r) => r.m === "linear");
  const gain = linear && best && linear.rmse ? (1 - (best.rmse as number) / (linear.rmse as number)) * 100 : null;
  return (
    <div className="eff">
      <div className="eff-bars">
        {rows.map((r, i) => (
          <div key={r.m} className={`eff-row ${r.m === best.m ? "best" : ""}`} data-reveal style={{ transitionDelay: `${i * 80}ms` }}>
            <span className="eff-name">{methodLabel(r.m)}</span>
            <span className="eff-track">
              <span className="eff-fill" style={{ "--w": `${((r.rmse as number) / max) * 100}%` } as React.CSSProperties} />
            </span>
            <span className="eff-val num">
              <CountUp value={r.rmse as number} /> K
            </span>
          </div>
        ))}
      </div>
      <div className="eff-side">
        {gain != null && (
          <div className="eff-big" data-reveal>
            <span className="display">
              <CountUp value={gain} digits={0} />%
            </span>
            <span className="hud">Lower mean RMSE than linear blending, {methodLabel(best.m)}</span>
          </div>
        )}
        <Bracket
          lines={[
            `Split: ${data.split}${data.final ? ", final run" : ""}`,
            `${data.total_samples} samples, 512 × 512 native crops`,
            "Mean RMSE in Kelvin over motion bins",
            <Link key="l" to="/results">
              Open full results
            </Link>,
          ]}
        />
      </div>
    </div>
  );
}

export default function Home() {
  const reduced = useReducedMotion();
  const mode = useDataMode();
  const { region, recon } = useHomeData();
  const compare = useMemo(() => {
    const r = recon.data?.results ?? [];
    const get = (m: string) => r.find((x) => x.method === m && gtMatch(x))?.metrics?.rmse ?? null;
    return { linear: get("linear"), astra: get("rife_astra") };
  }, [recon.data]);

  return (
    <div className="home">
      <Hero reduced={reduced} />

      <section className="sec" aria-labelledby="gap-h">
        <div className="wrap gap-grid">
          <div className="gap-text">
            <Scramble as="span" className="hud" text="[ 01 ] THE GAP" />
            <RevealText as="h2" id="gap-h" className="display h2" text="Between two scans, the clouds keep moving" />
            <p className="lede" data-reveal>
              GOES-16 photographs the full disk every ten minutes. Drag through the gap: the left frame is the simplest
              guess, a straight blend of the two scans. At each tick a real scan was taken, so you can see where the
              guess goes wrong.
            </p>
            {compare.linear != null && compare.astra != null && (
              <div className="gap-compare" data-reveal>
                <div>
                  <span className="hud">Linear blend</span>
                  <span className="num big">{fmt(compare.linear)} K</span>
                </div>
                <div className="astra">
                  <span className="hud">ASTRA model</span>
                  <span className="num big">{fmt(compare.astra)} K</span>
                </div>
                <p className="hud">RMSE against the first held-back scan of this crop, scored by the backend</p>
              </div>
            )}
            {mode === "sample" && (
              <p className="hud sample-note" data-reveal>
                Recorded sample: frames and scores are real backend output.
              </p>
            )}
          </div>
          <div data-reveal>
            {region.data ? (
              <GapScrubber region={region.data} />
            ) : region.error ? (
              <ErrorState error={region.error} what="the frames" />
            ) : (
              <Skeleton h={420} />
            )}
          </div>
        </div>
      </section>

      <section className="sec" aria-labelledby="how-h">
        <div className="wrap">
          <div className="sec-label">
            <RevealText as="h2" id="how-h" className="display h2" text="How ASTRA fills the gap" />
            <Scramble as="span" className="hud" text="[ 02 ] METHOD" />
          </div>
          <HowItWorks region={region.data} />
        </div>
      </section>

      <section className="sec" aria-labelledby="eff-h">
        <div className="wrap">
          <div className="sec-label">
            <RevealText as="h2" id="eff-h" className="display h2" text="Measured on days it never saw" />
            <Scramble as="span" className="hud" text="[ 03 ] EFFECTIVENESS" />
          </div>
          <Effectiveness />
        </div>
      </section>

      <section className="sec cta" aria-label="Open the Studio">
        <div className="wrap cta-inner">
          <Bracket lines={["Next step", "Pick a day, draw a region, run the models"]} />
          <Link to="/studio" className="cta-link" data-reveal>
            <RevealText className="display" text="Open the Studio" />
            <span className="cta-arrow" aria-hidden>
              →
            </span>
          </Link>
        </div>
      </section>
    </div>
  );
}
