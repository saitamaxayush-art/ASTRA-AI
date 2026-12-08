import { useEffect, useMemo, useRef } from "react";
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { useDemoScenes, useMethods, useReducedMotion } from "../api/hooks";
import type { MethodInfo, ReconResult } from "../api/types";
import { FlowField } from "../components/FlowField";
import { ErrorState, FrameBadge, FrameImg, Skeleton } from "../components/ui";
import { fmt, gtMatch, methodLabel, utcTime } from "../lib/format";
import "../styles/methods.css";

/** Plain-language explanations. Facts about each method's metadata come from GET /methods. */
const PROSE: Record<string, { how: string; fails: string }> = {
  linear: {
    how: "Blends the two scans pixel by pixel in Kelvin: at t = 0.25 the frame is 75% T0 and 25% T1. Nothing moves; brightness fades from one picture to the other.",
    fails: "Any cloud that moves shows up twice, as a faint ghost at its old and new place. Errors grow with motion and with the gap between scans.",
  },
  farneback: {
    how: "Classical dense optical flow (Farneback, 2003). It fits local polynomials to estimate where every pixel of T0 went by T1, then pushes T0 part of the way along that motion.",
    fails: "Warps from T0 only, so cloud that forms, decays or appears from behind other cloud cannot be explained. Over 60 minute gaps the one-sided estimate drifts.",
  },
  raft: {
    how: "RAFT-Small, a pretrained deep optical-flow network from torchvision. It iteratively refines a flow field from correlation features, then warps T0 in Kelvin.",
    fails: "Trained on everyday video, not infrared satellite data. Large crops are downscaled internally, which the backend reports in the frame metadata.",
  },
  rife: {
    how: "Practical-RIFE v4.25, a pretrained video frame-interpolation network. It estimates motion in both directions at once and blends both warped scans with a learned mask.",
    fails: "Learned on camera footage, it can smooth out thin, cold cloud edges, and it has never seen Kelvin brightness temperature.",
  },
  rife_astra: {
    how: "The same RIFE v4.25 network, fine-tuned on GOES-16 Band 13 Kelvin crops from 31 training days. Inputs use a fixed 170 to 340 K normalisation stored with the checkpoint.",
    fails: "Its output is smoother than the real scan: small, sharp features are softened. It was tuned on 20 to 60 minute gaps and one satellite band only.",
  },
  raft_refined: {
    how: "RAFT warp followed by a refinement U-Net trained on the old 8-bit pipeline.",
    fails: "Trained on per-scan normalised 8-bit images whose constants were not saved, so it cannot run on Kelvin data. Kept for the record only.",
  },
  direct_synthesis: {
    how: "A U-Net that synthesises the middle frame directly from T0, T1 and Farneback flow, trained on the old 8-bit pipeline.",
    fails: "Same problem as the refinement model: no stored normalisation, so it is disabled for Kelvin crops.",
  },
};

function useRevealOnScroll(dep: unknown) {
  // Marks sections with data-in once they reach 85% of the viewport height.
  // A data attribute (not className) so React re-renders never undo it.
  useEffect(() => {
    let raf = 0;
    const check = () => {
      const limit = window.innerHeight * 0.88;
      document.querySelectorAll<HTMLElement>(".m-sec:not([data-in])").forEach((el) => {
        if (el.getBoundingClientRect().top < limit) el.dataset.in = "1";
      });
    };
    const onScroll = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(check);
    };
    check();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, [dep]);
}

function useSampleOutputs(methods: MethodInfo[]) {
  const demo = useDemoScenes();
  const scene = useMemo(() => {
    const s = demo.data?.scenes ?? [];
    return s.length ? [...s].sort((a, b) => b.mean_motion_px - a.mean_motion_px)[0] : null;
  }, [demo.data]);
  const ready = methods.filter((m) => m.status === "ready").map((m) => m.id);
  const t = demo.data?.t_values?.[0];
  const region = useQuery({
    queryKey: ["methods-region", scene?.scene_id, scene?.bbox],
    queryFn: () => api.region({ scene_id: scene!.scene_id, t0_scan: scene!.t0_scan, t1_scan: scene!.t1_scan, bbox: scene!.bbox }),
    enabled: !!scene,
    staleTime: Infinity,
    retry: false,
  });
  const recon = useQuery({
    queryKey: ["methods-recon", scene?.scene_id, ready.join(","), t],
    queryFn: () =>
      api.reconstruct({
        scene_id: scene!.scene_id,
        t0_scan: scene!.t0_scan,
        t1_scan: scene!.t1_scan,
        bbox: scene!.bbox,
        methods: ready,
        t_values: [t!],
      }),
    enabled: !!scene && ready.length > 0 && t != null,
    staleTime: Infinity,
    retry: false,
  });
  return { region, recon, scene };
}

export default function Methods() {
  const reduced = useReducedMotion();
  const { data, error, isLoading, refetch } = useMethods();
  const methods = data?.methods ?? [];
  const { region, recon } = useSampleOutputs(methods);
  useRevealOnScroll(methods.length);
  const heroRef = useRef<HTMLElement>(null);

  const ordered = useMemo(() => {
    const order = ["linear", "farneback", "raft", "rife", "rife_astra"];
    return [...methods].sort((a, b) => {
      const ia = order.indexOf(a.id);
      const ib = order.indexOf(b.id);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
  }, [methods]);

  const gt = useMemo(() => {
    const r0 = recon.data?.results[0];
    const m = r0 ? gtMatch(r0) : null;
    return m && region.data ? region.data.ground_truths.find((g) => g.scene_scan_index === m.scene_scan_index) ?? null : null;
  }, [recon.data, region.data]);

  return (
    <div className="methods-page">
      <section className="m-hero" ref={heroRef}>
        <FlowField reduced={reduced} />
        <div className="wrap m-hero-text">
          <h1 className="display h1">How each method fills the gap</h1>
          <p className="lede">
            Most methods estimate where every pixel moved between the two scans, then carry the brightness along that
            motion. The lines behind this text are a motion field of that kind. Move your cursor to stir it.
          </p>
        </div>
      </section>

      <div className="wrap m-body">
        {isLoading && <Skeleton h={300} />}
        {!!error && <ErrorState error={error} what="the method list" onRetry={() => refetch()} />}
        {gt && region.data && (
          <p className="small muted sample-note">
            Each method below shows its real output on one demo crop at {utcTime(gt.timestamp_start)}, next to the scan
            that was actually taken then. One crop is an illustration, not an evaluation: see{" "}
            <Link to="/results">Results</Link>.
          </p>
        )}

        {ordered.map((m, i) => {
          const prose = PROSE[m.id];
          const out: ReconResult | undefined = recon.data?.results.find((r) => r.method === m.id);
          const legacy = m.status !== "ready";
          return (
            <section key={m.id} className={`m-sec ${legacy ? "legacy" : ""} ${m.id === "rife_astra" ? "ours" : ""}`} aria-labelledby={`m-${m.id}`}>
              <div className="m-index num">{String(i + 1).padStart(2, "0")}</div>
              <div className="m-text">
                <div className="row">
                  <span className="badge neutral">{m.kind}</span>
                  <span className={`badge ${legacy ? "warn" : "okb"}`}>{m.status}</span>
                </div>
                <h2 id={`m-${m.id}`} className="display h2">
                  {methodLabel(m.id)}
                </h2>
                <p className="m-desc">{m.description}</p>
                {prose && (
                  <dl className="m-prose">
                    <dt>How it works</dt>
                    <dd>{prose.how}</dd>
                    <dt>Where it fails</dt>
                    <dd>{prose.fails}</dd>
                  </dl>
                )}
                {m.notes && <p className="small muted">Backend note: {m.notes}</p>}
                {m.id === "rife_astra" && (m.training_days != null || m.best_val_rmse_k != null) && (
                  <div className="model-card">
                    <h3 className="small">Model card, from the backend</h3>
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
                    <p className="small muted">Sample output appears here when the backend is running.</p>
                  </div>
                )}
              </div>
            </section>
          );
        })}
        <p className="m-foot small muted">
          Display only: 170-340 K, cold = bright. Crops at native resolution, {recon.data ? `${recon.data.bbox_size[1]} × ${recon.data.bbox_size[0]} px` : "256 to 1024 px"}.
        </p>
      </div>
    </div>
  );
}
