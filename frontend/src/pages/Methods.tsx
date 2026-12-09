import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { useDemoScenes, useMethods, useReducedMotion, useResults } from "../api/hooks";
import type { MethodInfo, ReconResult } from "../api/types";
import { FlowField } from "../components/FlowField";
import { CountUp, RevealText, Scramble } from "../components/motion";
import { ErrorState, FrameBadge, FrameImg, Skeleton } from "../components/ui";
import { fmt, gtMatch, methodLabel, overallFromSummary, utcTime } from "../lib/format";
import "../styles/methods.css";

interface Prose {
  how: string;
  fails: string;
  chain: string[]; // the steps, in order
  uses: { flow: string; direction: string; data: string };
}

/** Plain-language explanations. Facts about each method's metadata come from GET /methods. */
const PROSE: Record<string, Prose> = {
  linear: {
    how: "Blends the two scans pixel by pixel in Kelvin: at t = 0.25 the frame is 75% T0 and 25% T1. Nothing moves; brightness fades from one picture to the other.",
    fails: "Any cloud that moves shows up twice, as a faint ghost at its old and new place. Errors grow with motion and with the gap between scans.",
    chain: ["T0 and T1", "Weight by (1 − t) and t", "Add in Kelvin", "Frame at t"],
    uses: { flow: "None", direction: "n/a", data: "None, no training" },
  },
  farneback: {
    how: "Classical dense optical flow (Farneback, 2003). It fits local polynomials to estimate where every pixel of T0 went by T1, then pushes T0 part of the way along that motion.",
    fails: "Warps from T0 only, so cloud that forms, decays or appears from behind other cloud cannot be explained. Over 60 minute gaps the one-sided estimate drifts.",
    chain: ["T0 and T1", "Estimate flow T0 to T1", "Warp T0 by t × flow", "Frame at t"],
    uses: { flow: "Classical", direction: "One way", data: "None, no training" },
  },
  raft: {
    how: "RAFT-Small, a pretrained deep optical-flow network from torchvision. It iteratively refines a flow field from correlation features, then warps T0 in Kelvin.",
    fails: "Trained on everyday video, not infrared satellite data. Large crops are downscaled internally, which the backend reports in the frame metadata.",
    chain: ["T0 and T1", "Refine flow with RAFT", "Warp T0 by t × flow", "Frame at t"],
    uses: { flow: "Learned", direction: "One way", data: "Everyday video" },
  },
  rife: {
    how: "Practical-RIFE v4.25, a pretrained video frame-interpolation network. It estimates motion in both directions at once and blends both warped scans with a learned mask.",
    fails: "Learned on camera footage, it can smooth out thin, cold cloud edges, and it has never seen Kelvin brightness temperature.",
    chain: ["T0 and T1", "Flow both ways + mask", "Warp T0 and T1", "Blend with mask", "Frame at t"],
    uses: { flow: "Learned", direction: "Both ways", data: "Everyday video" },
  },
  rife_astra: {
    how: "The same RIFE v4.25 network, fine-tuned on GOES-16 Band 13 Kelvin crops from 31 training days. Inputs use a fixed 170 to 340 K normalisation stored with the checkpoint.",
    fails: "Its output is smoother than the real scan: small, sharp features are softened. It was tuned on 20 to 60 minute gaps and one satellite band only.",
    chain: ["T0 and T1", "Flow both ways + mask", "Warp T0 and T1", "Blend with mask", "Frame at t"],
    uses: { flow: "Learned", direction: "Both ways", data: "GOES-16 Kelvin, 31 days" },
  },
  raft_refined: {
    how: "RAFT warp followed by a refinement U-Net trained on the old 8-bit pipeline.",
    fails: "Trained on per-scan normalised 8-bit images whose constants were not saved, so it cannot run on Kelvin data. Kept for the record only.",
    chain: ["T0 and T1", "RAFT warp", "Refine with U-Net", "8-bit frame"],
    uses: { flow: "Learned", direction: "One way", data: "Old 8-bit crops" },
  },
  direct_synthesis: {
    how: "A U-Net that synthesises the middle frame directly from T0, T1 and Farneback flow, trained on the old 8-bit pipeline.",
    fails: "Same problem as the refinement model: no stored normalisation, so it is disabled for Kelvin crops.",
    chain: ["T0, T1 and flow", "U-Net", "8-bit frame"],
    uses: { flow: "Classical", direction: "One way", data: "Old 8-bit crops" },
  },
};

const ORDER = ["linear", "farneback", "raft", "rife", "rife_astra", "raft_refined", "direct_synthesis"];

function useSampleOutputs(methods: MethodInfo[]) {
  const demo = useDemoScenes();
  const scene = useMemo(() => {
    const s = demo.data?.scenes ?? [];
    return s.length ? s.find((x) => x.t1_scan - x.t0_scan === 3) ?? s[0] : null;
  }, [demo.data]);
  const ready = methods.filter((m) => m.status === "ready").map((m) => m.id);
  const region = useQuery({
    queryKey: ["methods-region", scene?.scene_id, scene?.bbox?.join(",")],
    queryFn: () => api.region({ scene_id: scene!.scene_id, t0_scan: scene!.t0_scan, t1_scan: scene!.t1_scan, bbox: scene!.bbox }),
    enabled: !!scene,
    staleTime: Infinity,
    retry: false,
  });
  const t = region.data?.ground_truths[0]?.true_t;
  const recon = useQuery({
    queryKey: ["methods-recon", region.data?.scene_id, region.data?.bbox?.join(","), ready.join(","), t],
    queryFn: () =>
      api.reconstruct({
        scene_id: region.data!.scene_id,
        t0_scan: region.data!.t0.scene_scan_index,
        t1_scan: region.data!.t1.scene_scan_index,
        bbox: region.data!.bbox,
        methods: ready,
        t_values: [+t!.toFixed(6)],
      }),
    enabled: !!region.data && ready.length > 0 && t != null,
    staleTime: Infinity,
    retry: false,
  });
  return { region, recon };
}

/** Which section is under the reading line, for the sticky index. */
function useActiveSection(ids: string[]) {
  const [active, setActive] = useState(ids[0] ?? "");
  useEffect(() => {
    if (!ids.length) return;
    let raf = 0;
    const check = () => {
      const line = window.innerHeight * 0.38;
      let cur = ids[0];
      for (const id of ids) {
        const el = document.getElementById(`m-${id}`);
        if (el && el.getBoundingClientRect().top < line) cur = id;
      }
      setActive(cur);
    };
    const on = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(check);
    };
    check();
    window.addEventListener("scroll", on, { passive: true });
    window.addEventListener("resize", on);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", on);
      window.removeEventListener("resize", on);
    };
  }, [ids.join(",")]); // eslint-disable-line react-hooks/exhaustive-deps
  return active;
}

function Chain({ steps, tone }: { steps: string[]; tone: "ours" | "plain" }) {
  return (
    <ol className={`chain ${tone}`} aria-label="Processing steps">
      {steps.map((s, i) => (
        <li key={s} data-reveal style={{ transitionDelay: `${i * 90}ms` }}>
          <span className="hud">{String(i + 1).padStart(2, "0")}</span>
          <span>{s}</span>
        </li>
      ))}
    </ol>
  );
}

export default function Methods() {
  const reduced = useReducedMotion();
  const { data, error, isLoading, refetch } = useMethods();
  const results = useResults();
  const methods = data?.methods ?? [];
  const { region, recon } = useSampleOutputs(methods);

  const ordered = useMemo(
    () =>
      [...methods].sort((a, b) => {
        const ia = ORDER.indexOf(a.id);
        const ib = ORDER.indexOf(b.id);
        return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
      }),
    [methods],
  );
  const active = useActiveSection(ordered.map((m) => m.id));

  const gt = useMemo(() => {
    const r0 = recon.data?.results[0];
    const m = r0 ? gtMatch(r0) : null;
    return m && region.data ? region.data.ground_truths.find((g) => g.scene_scan_index === m.scene_scan_index) ?? null : null;
  }, [recon.data, region.data]);

  const meanRmse = (id: string) => (results.data ? overallFromSummary(results.data, id) : { rmse: null as number | null, n: 0 });
  const maxRmse = Math.max(...ordered.map((m) => meanRmse(m.id).rmse ?? 0), 0.001);

  return (
    <div className="methods-page">
      <section className="m-hero">
        <FlowField reduced={reduced} />
        <div className="wrap m-hero-text">
          <Scramble as="span" className="hud" text="[ METHODS ] FIVE WAYS TO FILL THE GAP" />
          <RevealText as="h1" className="display h1" text="How each method fills the gap" />
          <p className="lede" data-reveal>
            Most methods estimate where every pixel moved between the two scans, then carry the brightness along that
            motion. The lines behind this text are a motion field of that kind. Move your cursor to stir it.
          </p>
        </div>
      </section>

      <div className="wrap m-layout">
        <nav className="m-index" aria-label="Methods">
          <span className="hud">Index</span>
          <ol>
            {ordered.map((m, i) => (
              <li key={m.id} className={m.id === active ? "on" : ""}>
                <a
                  href={`#m-${m.id}`}
                  onClick={(e) => {
                    e.preventDefault();
                    document.getElementById(`m-${m.id}`)?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
                  }}
                >
                  <span className="num">{String(i + 1).padStart(2, "0")}</span>
                  <span>{methodLabel(m.id).split(" (")[0]}</span>
                  {m.status !== "ready" && <span className="hud">{m.status}</span>}
                </a>
              </li>
            ))}
          </ol>
          <p className="hud idx-note">
            Display only: 170-340 K, cold = bright. Crops at native resolution.
          </p>
        </nav>

        <div className="m-body">
          {isLoading && <Skeleton h={300} />}
          {!!error && <ErrorState error={error} what="the method list" onRetry={() => refetch()} />}
          {gt && region.data && (
            <p className="small muted sample-note">
              Each method shows its real output on one demo crop at {utcTime(gt.timestamp_start)}, beside the scan that
              was actually taken then. One crop is an illustration, not an evaluation: see{" "}
              <Link to="/results">Results</Link>.
            </p>
          )}

          {ordered.map((m, i) => {
            const prose = PROSE[m.id];
            const out: ReconResult | undefined = recon.data?.results.find((r) => r.method === m.id);
            const legacy = m.status !== "ready";
            const ours = m.id === "rife_astra";
            const mr = meanRmse(m.id);
            return (
              <article key={m.id} id={`m-${m.id}`} className={`m-sec ${legacy ? "legacy" : ""} ${ours ? "ours" : ""}`} aria-labelledby={`h-${m.id}`}>
                <header className="m-top">
                  <span className="m-index-n num">{String(i + 1).padStart(2, "0")}</span>
                  <div className="row">
                    <span className="badge neutral">{m.kind}</span>
                    <span className={`badge ${legacy ? "warn" : "okb"}`}>{m.status}</span>
                    {ours && <span className="badge reconstructed">our model</span>}
                  </div>
                </header>
                <RevealText as="h2" id={`h-${m.id}`} className="display h2" text={methodLabel(m.id)} />
                <p className="m-desc" data-reveal>
                  {m.description}
                </p>

                {prose && <Chain steps={prose.chain} tone={ours ? "ours" : "plain"} />}

                <div className="m-cols">
                  <div>
                    {prose && (
                      <dl className="m-prose">
                        <dt>How it works</dt>
                        <dd>{prose.how}</dd>
                        <dt>Where it fails</dt>
                        <dd>{prose.fails}</dd>
                      </dl>
                    )}
                    {prose && (
                      <dl className="facts-grid">
                        <div>
                          <dt className="hud">Motion</dt>
                          <dd>{prose.uses.flow}</dd>
                        </div>
                        <div>
                          <dt className="hud">Direction</dt>
                          <dd>{prose.uses.direction}</dd>
                        </div>
                        <div>
                          <dt className="hud">Learned from</dt>
                          <dd>{prose.uses.data}</dd>
                        </div>
                      </dl>
                    )}
                    {m.notes && <p className="small muted">Backend note: {m.notes}</p>}
                    {ours && (m.training_days != null || m.best_val_rmse_k != null) && (
                      <div className="model-card frame-panel">
                        <h3 className="hud">Model card, from the backend</h3>
                        <dl>
                          {m.rife_version && (
                            <>
                              <dt>Base</dt>
                              <dd>Practical-RIFE v{m.rife_version}</dd>
                            </>
                          )}
                          {m.training_days != null && (
                            <>
                              <dt>Training days</dt>
                              <dd className="num">{m.training_days}</dd>
                            </>
                          )}
                          {m.checkpoint_step != null && (
                            <>
                              <dt>Checkpoint step</dt>
                              <dd className="num">{m.checkpoint_step.toLocaleString()}</dd>
                            </>
                          )}
                          {m.best_val_rmse_k != null && (
                            <>
                              <dt>Best validation RMSE</dt>
                              <dd className="num">{fmt(m.best_val_rmse_k, 3)} K</dd>
                            </>
                          )}
                          {m.normalization && (
                            <>
                              <dt>Normalisation</dt>
                              <dd className="num">
                                {m.normalization.kelvin_min} to {m.normalization.kelvin_max} K, fixed
                              </dd>
                            </>
                          )}
                        </dl>
                      </div>
                    )}
                  </div>

                  <div className="m-visual">
                    {legacy ? (
                      <div className="legacy-box">
                        <p className="small">Not run on Kelvin data. The backend rejects it with a 422.</p>
                      </div>
                    ) : out ? (
                      <div className="pair">
                        <figure>
                          <div className="pair-img recon">
                            <FrameImg src={out.image} alt={`${methodLabel(m.id)} output`} />
                          </div>
                          <figcaption>
                            <FrameBadge kind="reconstructed" />
                            {out.metrics?.rmse != null && <span className="num small">RMSE {fmt(out.metrics.rmse)} K</span>}
                          </figcaption>
                        </figure>
                        {gt && (
                          <figure>
                            <div className="pair-img obs">
                              <FrameImg src={gt.image} alt="Real scan at the same moment" />
                            </div>
                            <figcaption>
                              <FrameBadge kind="observed" />
                              <span className="small muted">{utcTime(gt.timestamp_start)}</span>
                            </figcaption>
                          </figure>
                        )}
                      </div>
                    ) : recon.isLoading || region.isLoading ? (
                      <Skeleton h={240} />
                    ) : (
                      <div className="legacy-box">
                        <p className="small muted">Sample output appears here when it is available.</p>
                      </div>
                    )}

                    {!legacy && mr.rmse != null && (
                      <div className="m-score" data-reveal>
                        <div className="m-score-row">
                          <span className="hud">Mean RMSE on the test split</span>
                          <span className="num">
                            <CountUp value={mr.rmse} /> K
                          </span>
                        </div>
                        <span className="m-bar" aria-hidden>
                          <span className="m-bar-fill" style={{ "--w": `${(mr.rmse / maxRmse) * 100}%` } as React.CSSProperties} />
                        </span>
                        <span className="hud">{mr.n} samples, lower is better</span>
                      </div>
                    )}
                  </div>
                </div>
              </article>
            );
          })}

          {results.data && (
            <section className="glance" aria-labelledby="glance-h">
              <RevealText as="h2" id="glance-h" className="display h2" text="At a glance" />
              <div className="table-wrap" data-reveal>
                <table className="data">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>Motion</th>
                      <th>Direction</th>
                      <th>Learned from</th>
                      <th>Mean RMSE (K)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ordered
                      .filter((m) => m.status === "ready")
                      .map((m) => {
                        const p = PROSE[m.id];
                        const r = meanRmse(m.id).rmse;
                        const best = Math.min(...ordered.filter((x) => x.status === "ready").map((x) => meanRmse(x.id).rmse ?? Infinity));
                        return (
                          <tr key={m.id}>
                            <td>{methodLabel(m.id)}</td>
                            <td>{p?.uses.flow ?? "n/a"}</td>
                            <td>{p?.uses.direction ?? "n/a"}</td>
                            <td>{p?.uses.data ?? "n/a"}</td>
                            <td className={`num ${r != null && r === best ? "best" : ""}`}>{fmt(r)}</td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
              </div>
              <p className="small muted">Mean RMSE weighted over motion bins, test split, Kelvin. From the backend's saved evaluation.</p>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
