import { useEffect, useRef } from "react";

/**
 * Gold light-ribbons that leave one point on the left (T0) and arrive at one
 * point on the right (T1), bending through the gap between them: the space
 * the reconstruction has to fill. Drawn with additive blending on a 2D canvas.
 */
export function Ribbons({ reduced }: { reduced: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    const g = c.getContext("2d")!;
    let w = 0;
    let h = 0;
    const resize = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      w = c.clientWidth;
      h = c.clientHeight;
      c.width = w * dpr;
      c.height = h * dpr;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const LINES = 46;
    let raf = 0;
    const draw = (time: number) => {
      const t = time * 0.00022;
      g.clearRect(0, 0, w, h);
      g.globalCompositeOperation = "lighter";
      const cy = h * 0.58;
      for (let i = 0; i < LINES; i++) {
        const k = i / (LINES - 1) - 0.5;
        const amp = h * (0.18 + 0.12 * Math.sin(t * 1.3 + i * 0.21));
        const grad = g.createLinearGradient(0, 0, w, 0);
        const a = 0.05 + 0.22 * (1 - Math.abs(k) * 1.7);
        grad.addColorStop(0, `rgba(228,182,94,0)`);
        grad.addColorStop(0.25, `rgba(228,182,94,${a})`);
        grad.addColorStop(0.5, `rgba(255,226,160,${a * 1.25})`);
        grad.addColorStop(0.75, `rgba(228,182,94,${a})`);
        grad.addColorStop(1, `rgba(228,182,94,0)`);
        g.strokeStyle = grad;
        g.lineWidth = 1 + (1 - Math.abs(k) * 2) * 1.2;
        g.beginPath();
        const steps = 90;
        for (let s = 0; s <= steps; s++) {
          const u = s / steps;
          const x = u * w;
          const env = Math.sin(Math.PI * u); // pinned at both ends
          const y =
            cy +
            env * (k * amp * 1.6 + Math.sin(u * 5.2 + t * 2 + i * 0.13) * amp * 0.22) +
            Math.sin(u * 2.2 - t) * h * 0.05 * env;
          if (s === 0) g.moveTo(x, y);
          else g.lineTo(x, y);
        }
        g.stroke();
      }
      g.globalCompositeOperation = "source-over";
      if (!reduced) raf = requestAnimationFrame(draw);
    };
    resize();
    window.addEventListener("resize", resize);
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
    };
  }, [reduced]);
  return <canvas ref={ref} className="ribbons" aria-hidden />;
}
