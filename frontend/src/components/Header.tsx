import { useEffect, useRef, useState } from "react";
import { NavLink, Link, useLocation } from "react-router";
import { Menu, X } from "lucide-react";
import { useDataMode, useHealth } from "../api/hooks";
import { API_URL } from "../api/client";

const NAV = [
  { to: "/", label: "Story" },
  { to: "/studio", label: "Studio" },
  { to: "/demo", label: "Demo" },
  { to: "/results", label: "Results" },
  { to: "/methods", label: "Methods" },
  { to: "/about", label: "About" },
];
const TICKS = 64;

export function Mark({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden>
      <circle cx="12" cy="12" r="8.5" stroke="currentColor" strokeWidth="1.2" />
      <path d="M2 12h20" stroke="var(--recon)" strokeWidth="1.2" />
      <path d="M12 3.5v17" stroke="currentColor" strokeWidth="0.8" strokeDasharray="1.5 2" />
    </svg>
  );
}

function useUtcClock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return `${String(now.getUTCHours()).padStart(2, "0")}:${String(now.getUTCMinutes()).padStart(2, "0")}:${String(now.getUTCSeconds()).padStart(2, "0")}`;
}

function Ruler() {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let raf = 0;
    const on = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const max = document.documentElement.scrollHeight - window.innerHeight;
        const p = max > 0 ? window.scrollY / max : 0;
        const n = Math.round(p * TICKS);
        ref.current?.querySelectorAll("i").forEach((t, i) => t.classList.toggle("on", i < n));
      });
    };
    on();
    window.addEventListener("scroll", on, { passive: true });
    window.addEventListener("resize", on);
    return () => {
      window.removeEventListener("scroll", on);
      window.removeEventListener("resize", on);
    };
  }, []);
  return (
    <div className="ruler" ref={ref} aria-hidden>
      {Array.from({ length: TICKS }, (_, i) => (
        <i key={i} />
      ))}
    </div>
  );
}

function ModeChip() {
  const mode = useDataMode();
  const { data } = useHealth();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);
  const label = mode === null ? "Checking" : mode === "live" ? (data?.device === "cuda" ? "Live, GPU" : "Live") : "Sample";
  return (
    <div ref={ref}>
      <button className="mode-chip" aria-expanded={open} aria-haspopup="dialog" onClick={() => setOpen((o) => !o)}>
        <span className={`mode-dot ${mode ?? ""}`} aria-hidden />
        {label}
      </button>
      {open && (
        <div className="status-pop" role="dialog" aria-label="Data source">
          <div className="hud">Data source</div>
          {mode === "sample" ? (
            <>
              <p style={{ margin: "0.5rem 0" }}>
                <strong>Recorded sample.</strong> No backend answered at <span className="num">{API_URL}</span>, so
                pages show real responses recorded from the ASTRA backend on 8 Dec 2026.
              </p>
              <p className="small muted" style={{ margin: 0 }}>
                The recording holds one crop (5 Jan 2024, 256 × 256 px). Start the backend and reload to use all 45
                days.
              </p>
            </>
          ) : mode === "live" && data ? (
            <dl>
              <dt>Backend</dt>
              <dd className="num">{API_URL}</dd>
              <dt>Device</dt>
              <dd>{data.gpu_name ?? data.device}</dd>
              <dt>Scenes</dt>
              <dd className="num">{data.num_scenes}</dd>
              <dt>Ready methods</dt>
              <dd className="num">{data.ready_methods?.length ?? "n/a"}</dd>
              {data.quality_summary && (
                <>
                  <dt>Scans ok / masked</dt>
                  <dd className="num">
                    {data.quality_summary.ok ?? 0} / {data.quality_summary.ok_masked ?? 0}
                  </dd>
                </>
              )}
            </dl>
          ) : (
            <p className="small muted">Checking for a backend.</p>
          )}
        </div>
      )}
    </div>
  );
}

export function Header() {
  const [menu, setMenu] = useState(false);
  const loc = useLocation();
  const clock = useUtcClock();
  useEffect(() => setMenu(false), [loc.pathname]);

  return (
    <>
      <header className="site-header">
        <Link to="/" className="brand" aria-label="ASTRA home">
          <Mark />
          <span className="brand-word">ASTRA</span>
        </Link>
        <div className="hdr-meta">
          <span className="hud">
            <strong>GOES-16</strong> 75.2°W, <span className="num">{clock}</span> UTC
          </span>
          <nav className="hdr-nav" aria-label="Primary">
            {NAV.map((l) => (
              <NavLink key={l.to} to={l.to} end className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
                {l.label}
              </NavLink>
            ))}
          </nav>
        </div>
        <div className="ruler-cell">
          <Ruler />
        </div>
        <div className="hdr-right">
          <ModeChip />
          <Link to="/studio" className="btn-bracket">
            Open Studio
          </Link>
          <button
            className="btn quiet menu-btn"
            aria-label={menu ? "Close menu" : "Open menu"}
            aria-expanded={menu}
            onClick={() => setMenu((m) => !m)}
          >
            {menu ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </header>
      {menu && (
        <nav className="mobile-nav" aria-label="Mobile">
          {NAV.map((l, i) => (
            <NavLink key={l.to} to={l.to} end>
              <span>{l.label}</span>
              <span className="hud">{String(i + 1).padStart(2, "0")}</span>
            </NavLink>
          ))}
        </nav>
      )}
    </>
  );
}
