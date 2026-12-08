import { useState } from "react";
import { Download } from "lucide-react";
import { api } from "../../api/client";
import { errorText } from "../../api/hooks";
import type { ReconResult, ReconstructRequest, ReconstructResponse } from "../../api/types";
import { FrameImg, Notice } from "../../components/ui";
import { fmt, fmtT, gtMatch, methodLabel, utcTime } from "../../lib/format";

type Tab = "metrics" | "residual" | "confidence" | "provenance" | "export";

const TURBO = "linear-gradient(90deg,#30123b,#4662d7,#36aaf9,#1ae4b6,#72fe5e,#c8ef34,#faba39,#f66b19,#ca2a04,#7a0403)";
const VIRIDIS = "linear-gradient(90deg,#440154,#414487,#2a788e,#22a884,#7ad151,#fde725)";

function Legend({ gradient, min, max, unit }: { gradient: string; min: string; max: string; unit: string }) {
  return (
    <div className="legend">
      <span className="legend-bar" style={{ background: gradient }} />
      <span className="legend-ticks num small">
        <span>{min}</span>
        <span>{unit}</span>
        <span>{max}</span>
      </span>
    </div>
  );
}

export function AnalysisDrawer({
  response,
  request,
  current,
  receivedAt,
  elapsedMs,
}: {
  response: ReconstructResponse;
  request: ReconstructRequest;
  current: ReconResult | null;
  receivedAt: Date;
  elapsedMs: number;
}) {
  const [tab, setTab] = useState<Tab>("metrics");
  const [exporting, setExporting] = useState<string | null>(null);
  const [exportMsg, setExportMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [exportMethod, setExportMethod] = useState(request.methods[0]);

  const inBrowser = !!(current?.method_metadata as { computed_in_browser?: boolean } | undefined)?.computed_in_browser;
  const atT = current ? response.results.filter((r) => Math.abs(r.t - current.t) < 1e-4) : [];
  const hasMetrics = atT.some((r) => r.metrics && r.metrics.rmse != null);
  const best = hasMetrics
    ? atT.reduce((a, b) => ((a.metrics?.rmse ?? Infinity) <= (b.metrics?.rmse ?? Infinity) ? a : b))
    : null;

  const doExport = async (format: "gif" | "png" | "json") => {
    setExporting(format);
    setExportMsg(null);
    try {
      const name = await api.exportFile({
        scene_id: request.scene_id,
        t0_scan: request.t0_scan,
        t1_scan: request.t1_scan,
        bbox: request.bbox,
        method: exportMethod,
        t_values: request.t_values,
        format,
      });
      setExportMsg({ ok: true, text: `Downloaded ${name}` });
    } catch (e) {
      setExportMsg({ ok: false, text: errorText(e) });
    } finally {
      setExporting(null);
    }
  };

  return (
    <aside className="drawer" aria-label="Analysis">
      <div className="drawer-tabs" role="tablist">
        {(["metrics", "residual", "confidence", "provenance", "export"] as Tab[]).map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
            {t[0].toUpperCase() + t.slice(1)}
          </button>
        ))}
      </div>

      <div className="drawer-body" role="tabpanel">
        {!current && <p className="small muted">Select a reconstructed frame on the timeline to analyse it.</p>}

        {current && tab === "metrics" && (
          <>
            <p className="small muted">
              All methods at t = {fmtT(current.t)}. Kelvin, native {response.bbox_size[1]} × {response.bbox_size[0]} px,
              data range {response.data_range_kelvin} K (170-340 K).
            </p>
            {!hasMetrics ? (
              <Notice title="No ground truth at this t">
                <p>
                  {current.metrics?.reason ??
                    "No real scan was taken at this moment, so there is nothing to score against. Pick t values on the held-back scans to get metrics."}
                </p>
              </Notice>
            ) : (
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>RMSE (K)</th>
                      <th>MAE (K)</th>
                      <th>SSIM</th>
                      <th>PSNR (dB)</th>
                      <th>Cold &lt;235 K RMSE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {atT.map((r) => (
                      <tr key={r.method}>
                        <td>{methodLabel(r.method)}</td>
                        <td className={`num ${best?.method === r.method ? "best" : ""}`}>{fmt(r.metrics?.rmse)}</td>
                        <td className="num">{fmt(r.metrics?.mae)}</td>
                        <td className="num">{fmt(r.metrics?.ssim, 3)}</td>
                        <td className="num">{fmt(r.metrics?.psnr_db, 1)}</td>
                        <td className="num">
                          {r.metrics?.cold_pixel_rmse == null ? (
                            <span className="muted" title="No pixels colder than 235 K in this crop">
                              none
                            </span>
                          ) : (
                            fmt(r.metrics.cold_pixel_rmse)
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {hasMetrics && gtMatch(current) && (
              <p className="small muted">
                Compared with the real scan at {utcTime(gtMatch(current)!.timestamp_start)} (scan{" "}
                {gtMatch(current)!.scene_scan_index}, true t = {fmtT(gtMatch(current)!.true_t)}). One crop only: see
                Results for the test-set evaluation.
              </p>
            )}
          </>
        )}

        {current && tab === "residual" && (
          <>
            {current.residual ? (
              <>
                <p className="small muted">
                  |reconstruction − real scan| for {methodLabel(current.method)} at t = {fmtT(current.t)}. Mean{" "}
                  <span className="num">{fmt(current.residual.mean_error_k)} K</span>, max{" "}
                  <span className="num">{fmt(current.residual.max_error_k)} K</span>.
                </p>
                <div className="map">
                  <FrameImg src={current.residual.image} alt="Residual error map" pixelated />
                </div>
                {inBrowser && <p className="kelvin-note">Image redrawn in the browser from the recorded real frames. Statistics are the backend's.</p>}
                <Legend gradient={TURBO} min="0 K" max={`${fmt(current.residual.max_error_k, 1)} K`} unit="absolute error" />
              </>
            ) : (
              <Notice title="No residual map">
                <p>Residuals need a real scan at this exact t. None exists here.</p>
              </Notice>
            )}
          </>
        )}

        {current && tab === "confidence" && (
          <>
            {current.confidence ? (
              <>
                <p className="small muted">
                  Heuristic, not a calibrated uncertainty: exp(−|warped T0 − warped T1| / 10 K), a flow-consistency
                  check. Mean <span className="num">{fmt(current.confidence.mean, 3)}</span>.
                </p>
                <div className="map">
                  <FrameImg src={current.confidence.image} alt="Heuristic confidence map" pixelated />
                </div>
                {inBrowser && <p className="kelvin-note">Image redrawn in the browser from the recorded real frames. Statistics are the backend's.</p>}
                <Legend gradient={VIRIDIS} min="0" max="1" unit="heuristic confidence" />
                <p className="small">
                  Spearman correlation with true error:{" "}
                  <span className="num">
                    {current.spearman_confidence_error == null ? "n/a (no real scan)" : fmt(current.spearman_confidence_error, 3)}
                  </span>
                  {current.spearman_confidence_error != null && (
                    <span className="muted"> (negative means low confidence lines up with high error)</span>
                  )}
                </p>
              </>
            ) : (
              <p className="small muted">This method returned no confidence map.</p>
            )}
          </>
        )}

        {current && tab === "provenance" && (
          <dl className="prov">
            <dt>Frame</dt>
            <dd>RECONSTRUCTED</dd>
            <dt>Method</dt>
            <dd>{methodLabel(current.method)}</dd>
            <dt>Model version</dt>
            <dd className="num">{current.model_version}</dd>
            <dt>t</dt>
            <dd className="num">{current.t}</dd>
            <dt>Served from cache</dt>
            <dd>{current.cached ? "yes" : "no"}</dd>
            <dt>Output range</dt>
            <dd className="num">
              {fmt(current.min_kelvin)} to {fmt(current.max_kelvin)} K
            </dd>
            <dt>Downscaled</dt>
            <dd>{current.method_metadata?.downscaled ? "yes (see metadata)" : "no, native resolution"}</dd>
            {current.method_metadata && "device" in current.method_metadata && (
              <>
                <dt>Device</dt>
                <dd>{String(current.method_metadata.device)}</dd>
              </>
            )}
            <dt>Scene</dt>
            <dd className="num">{response.scene_id}</dd>
            <dt>Scans</dt>
            <dd className="num">
              T0 #{response.t0_scan}, T1 #{response.t1_scan}
            </dd>
            <dt>bbox</dt>
            <dd className="num">[{response.bbox.join(", ")}]</dd>
            <dt>Received</dt>
            <dd className="num">
              {receivedAt.toLocaleTimeString()} ({(elapsedMs / 1000).toFixed(2)} s round trip, timed in the browser)
            </dd>
          </dl>
        )}

        {tab === "export" && (
          <div className="stack">
            <p className="small muted">
              The backend re-runs the request and returns a file. GIF and PNG use the display mapping (170-340 K, cold =
              bright); JSON carries the Kelvin metrics.
            </p>
            <label className="field">
              <span>Method</span>
              <select value={exportMethod} onChange={(e) => setExportMethod(e.target.value)}>
                {request.methods.map((m) => (
                  <option key={m} value={m}>
                    {methodLabel(m)}
                  </option>
                ))}
              </select>
            </label>
            <div className="row">
              {(["gif", "png", "json"] as const).map((f) => (
                <button key={f} className="btn ghost sm" disabled={!!exporting} onClick={() => doExport(f)}>
                  <Download size={14} aria-hidden /> {exporting === f ? "Preparing" : f.toUpperCase()}
                </button>
              ))}
            </div>
            {exportMsg && (
              <Notice tone={exportMsg.ok ? "info" : "error"} title={exportMsg.ok ? "Export ready" : "Export failed"}>
                <p>{exportMsg.text}</p>
              </Notice>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
