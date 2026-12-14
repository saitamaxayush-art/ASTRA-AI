import { useEffect, useRef } from "react";
import { Link } from "react-router";
import { useHealth, usePreview, useReducedMotion, useScenes } from "../api/hooks";
import { FrameBadge } from "../components/ui";
import { RevealText, Scramble } from "../components/motion";
import { utcDate, utcTime } from "../lib/format";
import "../styles/about.css";

const PIPELINE = [
  {
    t: "Download",
    d: "Full-disk ABI-L2-CMIPF Band 13 files are fetched anonymously from NOAA's public noaa-goes16 archive on AWS: 45 days, two consecutive hours each.",
  },
  {
    t: "Store in Kelvin",
    d: "Each scan is kept as brightness temperature, encoded as round((K − 150) × 100) in 16 bits, with missing, clipped and sensor-maximum pixels marked invalid.",
  },
  {
    t: "Split by date",
    d: "Days, not crops, go to training (31), validation (7) and test (7), so no test day ever leaks into training.",
  },
  {
    t: "Reconstruct",
    d: "For a crop and two scans, each method produces frames at the requested t values, at native resolution and in Kelvin.",
  },
  {
    t: "Score",
    d: "Where a real scan exists at that t, RMSE, MAE, SSIM, PSNR and cold-pixel RMSE are computed against it, over a fixed 170 K range.",
  },
];

/** The disk develops as the reader scrolls: the scan reveals line by line. */
function ScrollScan() {
  const scenes = useScenes();
  const scene = scenes.data?.scenes[0] ?? null;
  const preview = usePreview(scene?.id, 0, 1024);
  const reduced = useReducedMotion();
  const wrap = useRef<HTMLDivElement>(null);
  const img = useRef<HTMLDivElement>(null);
  const line = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (reduced) return;
    let raf = 0;
    const on = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        if (!wrap.current || !img.current || !line.current) return;
        const r = wrap.current.getBoundingClientRect();
        const p = Math.min(1, Math.max(0, (window.innerHeight * 0.85 - r.top) / (r.height * 0.9)));
        img.current.style.clipPath = `inset(0 0 ${(1 - p) * 100}% 0)`;
        line.current.style.top = `${p * 100}%`;
        line.current.style.opacity = p > 0 && p < 1 ? "1" : "0";
      });
    };
    on();
    window.addEventListener("scroll", on, { passive: true });
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", on);
    };
  }, [reduced, preview.data]);

  return (
    <figure className="scroll-scan" ref={wrap}>
      <div className={`ss-disk ${preview.data ? "" : "empty"}`}>
        <div className="ss-img" ref={img}>
          {preview.data ? <img src={preview.data} alt={`GOES-16 Band 13 full disk, ${scene ? utcDate(scene.scans[0].timestamp_start) : ""}`} /> : <div className="ss-empty" />}
        </div>
        <div className="ss-line" ref={line} aria-hidden />
      </div>
      <figcaption>
        {preview.data && scene ? (
          <>
            <FrameBadge kind="observed" />
            <span className="small">
              Full disk, {utcDate(scene.scans[0].timestamp_start)} {utcTime(scene.scans[0].timestamp_start)}. Display only
              (170-340 K, cold = bright).
            </span>
          </>
        ) : (
          <span className="small muted">A real full-disk scan appears here when the backend is running.</span>
        )}
      </figcaption>
    </figure>
  );
}

export default function About() {
  const health = useHealth();
  return (
    <div className="page about-page">
      <div className="wrap">
        <header className="about-head">
          <Scramble as="span" className="hud" text="[ ABOUT ] DATA AND CREDITS" />
          <RevealText as="h1" className="display h1" text="Data, method and credits" />
          <p className="lede" data-reveal>
            ASTRA is a university project in Engineering Design and Innovation. It asks one question: how well can the
            minutes between two geostationary infrared scans be rebuilt, and how do we know?
          </p>
        </header>

        <section className="about-grid">
          <div className="about-text">
            <h2 className="h3">The data</h2>
            <p>
              NOAA's GOES-16 satellite sits 35,786 km above the equator at 75.2° W. Its Advanced Baseline Imager records
              the full disk in 16 bands. ASTRA uses Band 13 only: the 10.35 µm clean longwave infrared window, which
              measures the temperature of cloud tops and the ground, day and night.
            </p>
            <p>
              A full-disk scan is 5424 by 5424 pixels at 2 km per pixel at the sub-satellite point. Scans used here are
              10 minutes apart. Images on this site use a fixed display mapping from 170 to 340 K with cold shown
              bright; every number is computed on the Kelvin values, never on the picture.
            </p>
            <h2 className="h3">The pipeline</h2>
            <ol className="pipeline">
              {PIPELINE.map((p, i) => (
                <li key={p.t}>
                  <span className="num">{String(i + 1).padStart(2, "0")}</span>
                  <div>
                    <strong>{p.t}</strong>
                    <p>{p.d}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>
          <ScrollScan />
        </section>

        <section className="about-cols">
          <div>
            <h2 className="h3">Ground rules</h2>
            <ul className="rules">
              <li>Every image is marked OBSERVED (a real scan) or RECONSTRUCTED (a method's output).</li>
              <li>Every metric is in Kelvin, at native resolution, on the stated region.</li>
              <li>A score is shown only when a real scan exists for that exact moment.</li>
              <li>When the backend is offline, the site says so instead of showing stand-in numbers or pictures.</li>
            </ul>
          </div>
          <div>
            <h2 className="h3">Credits and licences</h2>
            <ul className="credits">
              <li>
                <strong>Satellite data</strong>: NOAA GOES-16 ABI-L2-CMIPF Band 13, public noaa-goes16 archive on AWS.
              </li>
              <li>
                <strong>Practical-RIFE v4.25</strong>: MIT License, Copyright (c) 2021 hzwer. Base of the fine-tuned model.
              </li>
              <li>
                <strong>RAFT-Small</strong>: torchvision.models.optical_flow.raft_small.
              </li>
              <li>
                <strong>Farneback optical flow</strong>: OpenCV.
              </li>
              <li>
                <strong>GOES-R spacecraft 3D model</strong>: NASA, from science.nasa.gov (GOES Spacecraft 3d Model page).
              </li>
              <li>
                <strong>Typefaces</strong>: Archivo and JetBrains Mono, SIL Open Font License, self-hosted.
              </li>
            </ul>
          </div>
          <div>
            <h2 className="h3">This installation</h2>
            {health.data ? (
              <dl className="inst">
                <dt>Backend</dt>
                <dd>online</dd>
                <dt>Device</dt>
                <dd>
                  {health.data.device}
                  {health.data.gpu_name ? `, ${health.data.gpu_name}` : ""}
                </dd>
                <dt>Scenes</dt>
                <dd className="num">{health.data.num_scenes}</dd>
                <dt>Ready methods</dt>
                <dd>{health.data.ready_methods?.join(", ") ?? "n/a"}</dd>
              </dl>
            ) : (
              <p className="small muted">Backend offline. Start it to see device and data details here.</p>
            )}
            <p className="small">
              Read <Link to="/methods">how each method works</Link> or the <Link to="/results">measured results</Link>.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
