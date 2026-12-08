import { useEffect, useState, type ReactNode } from "react";
import { AlertTriangle, Info, WifiOff } from "lucide-react";
import type { FrameKind } from "../api/types";
import { errorText, isOffline, useDataMode } from "../api/hooks";
import { API_URL } from "../api/client";
import { KELVIN_MAX, KELVIN_MIN } from "../lib/format";

export function FrameBadge({ kind }: { kind: FrameKind }) {
  return (
    <span className={`badge ${kind}`} title={kind === "observed" ? "Real GOES-16 scan" : "Produced by a reconstruction method"}>
      {kind === "observed" ? "OBSERVED" : "RECONSTRUCTED"}
    </span>
  );
}

export function DisplayNote({ className = "" }: { className?: string }) {
  return (
    <span className={`kelvin-note ${className}`}>
      Display only ({KELVIN_MIN}-{KELVIN_MAX} K, cold = bright)
    </span>
  );
}

export function Notice({
  tone = "info",
  title,
  children,
}: {
  tone?: "info" | "error" | "neutral";
  title?: ReactNode;
  children?: ReactNode;
}) {
  const Icon = tone === "error" ? AlertTriangle : Info;
  return (
    <div className={`notice ${tone}`} role={tone === "error" ? "alert" : "status"}>
      <Icon size={16} aria-hidden />
      <div>
        {title && <strong>{title}</strong>}
        {children}
      </div>
    </div>
  );
}

/** Honest error state. Distinguishes "backend not running" from an API error. */
export function ErrorState({ error, what, onRetry }: { error: unknown; what: string; onRetry?: () => void }) {
  if (isOffline(error)) {
    return (
      <div className="notice error" role="alert">
        <WifiOff size={16} aria-hidden />
        <div>
          <strong>Backend offline</strong>
          <p>
            Could not load {what}. Start the ASTRA backend at <span className="num">{API_URL}</span> and try again.
          </p>
          {onRetry && (
            <button className="btn ghost sm" style={{ marginTop: "0.6rem" }} onClick={onRetry}>
              Try again
            </button>
          )}
        </div>
      </div>
    );
  }
  return (
    <Notice tone="error" title={`Could not load ${what}`}>
      <p>{errorText(error)}</p>
      {onRetry && (
        <button className="btn ghost sm" style={{ marginTop: "0.6rem" }} onClick={onRetry}>
          Try again
        </button>
      )}
    </Notice>
  );
}

export function Skeleton({ h = 16, w = "100%", style }: { h?: number | string; w?: number | string; style?: React.CSSProperties }) {
  return <div className="skeleton" style={{ height: h, width: w, ...style }} aria-hidden />;
}

/** Image with an honest fallback when the backend returned no (or a broken) PNG. */
export function FrameImg({
  src,
  alt,
  className,
  fallback,
  pixelated = false,
}: {
  src: string | null | undefined;
  alt: string;
  className?: string;
  fallback?: string;
  pixelated?: boolean;
}) {
  const [failed, setFailed] = useState(false);
  const mode = useDataMode();
  useEffect(() => setFailed(false), [src]);
  if (!src || failed) {
    const text = fallback ?? (mode === "sample" ? "Image was cut from the recording. Needs the live backend." : "Image not returned");
    return <div className={`img-missing ${className ?? ""}`}>{text}</div>;
  }
  return (
    <img
      src={src}
      alt={alt}
      className={className}
      draggable={false}
      style={pixelated ? { imageRendering: "pixelated" } : undefined}
      onError={() => setFailed(true)}
    />
  );
}
