import { useEffect, useRef, useState, type ElementType, type ReactNode } from "react";
import { useReducedMotion } from "../api/hooks";

const GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/<>[]=+*";

/**
 * Text that decodes from scrambled glyphs into place when it scrolls into
 * view, like the reference site's telemetry. Screen readers get the final
 * text immediately via aria-label.
 */
export function Scramble({
  text,
  as: Tag = "span",
  className,
  duration = 900,
  delay = 0,
}: {
  text: string;
  as?: ElementType;
  className?: string;
  duration?: number;
  delay?: number;
}) {
  const reduced = useReducedMotion();
  const ref = useRef<HTMLElement>(null);
  const [out, setOut] = useState(reduced ? text : text.replace(/[^\s]/g, " "));

  useEffect(() => {
    if (reduced) {
      setOut(text);
      return;
    }
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    let started = false;
    const run = () => {
      const t0 = performance.now() + delay;
      const tick = (now: number) => {
        const p = Math.min(1, Math.max(0, (now - t0) / duration));
        const fixed = Math.floor(p * text.length);
        let s = "";
        for (let i = 0; i < text.length; i++) {
          const c = text[i];
          if (c === " " || i < fixed) s += c;
          else if (p > 0 && i < fixed + 6) s += GLYPHS[(Math.random() * GLYPHS.length) | 0];
          else s += " ";
        }
        setOut(s);
        if (p < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    };
    const io = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting && !started) {
          started = true;
          run();
          io.disconnect();
        }
      },
      { threshold: 0.2 },
    );
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [text, reduced, duration, delay]);

  return (
    <Tag ref={ref} className={className} aria-label={text}>
      <span aria-hidden style={{ whiteSpace: "pre-wrap" }}>
        {out}
      </span>
    </Tag>
  );
}

/** Counts up to a real value once visible. */
export function CountUp({ value, digits = 2, duration = 1400 }: { value: number; digits?: number; duration?: number }) {
  const reduced = useReducedMotion();
  const ref = useRef<HTMLSpanElement>(null);
  const [v, setV] = useState(reduced ? value : 0);
  useEffect(() => {
    if (reduced) {
      setV(value);
      return;
    }
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      const t0 = performance.now();
      const tick = (now: number) => {
        const p = Math.min(1, (now - t0) / duration);
        setV(value * (1 - Math.pow(1 - p, 3)));
        if (p < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    });
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [value, reduced, duration]);
  return (
    <span ref={ref} aria-label={value.toFixed(digits)}>
      <span aria-hidden>{v.toFixed(digits)}</span>
    </span>
  );
}

/** Watches every [data-reveal] element in the document and marks it when seen. */
export function useGlobalReveal(dep: unknown) {
  useEffect(() => {
    const io = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          if (e.isIntersecting) {
            (e.target as HTMLElement).dataset.shown = "1";
            io.unobserve(e.target);
          }
        }),
      { threshold: 0.12, rootMargin: "0px 0px -6% 0px" },
    );
    const scan = () =>
      document.querySelectorAll<HTMLElement>("[data-reveal]:not([data-shown])").forEach((el) => io.observe(el));
    scan();
    const mo = new MutationObserver(scan);
    mo.observe(document.body, { childList: true, subtree: true });
    return () => {
      io.disconnect();
      mo.disconnect();
    };
  }, [dep]);
}

/** Bracketed HUD caption: "//", indented lines, "};" */
export function Bracket({ lines, className = "" }: { lines: ReactNode[]; className?: string }) {
  return (
    <div className={`bracket ${className}`}>
      {lines.map((l, i) => (
        <span className="ind" key={i}>
          {l}
        </span>
      ))}
    </div>
  );
}

/**
 * Headline that rises word by word out of a clipping mask when first seen.
 * Every heading on the site uses this so the entrance feels the same everywhere.
 */
export function RevealText({
  text,
  as: Tag = "span",
  className,
  delay = 0,
  id,
}: {
  text: string;
  as?: ElementType;
  className?: string;
  delay?: number;
  id?: string;
}) {
  const ref = useRef<HTMLElement>(null);
  const [shown, setShown] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) {
          setShown(true);
          io.disconnect();
        }
      },
      { threshold: 0.2 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);
  const words = text.split(" ");
  return (
    <Tag ref={ref} id={id} className={`${className ?? ""} reveal-text ${shown ? "shown" : ""}`} aria-label={text}>
      {words.map((w, i) => (
        <span key={i} aria-hidden>
          <span className="rt-mask">
            <span className="rt-word" style={{ transitionDelay: `${delay + i * 60}ms` }}>
              {w}
            </span>
          </span>
          {i < words.length - 1 ? " " : ""}
        </span>
      ))}
    </Tag>
  );
}
