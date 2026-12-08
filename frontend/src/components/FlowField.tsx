import { useEffect, useRef } from "react";

/**
 * A dense motion field drawn as particle trails, the way optical flow is
 * usually visualised. The cursor adds a vortex, so visitors can push the
 * "clouds" around and see what a flow estimator has to recover.
 */
export function FlowField({ reduced, color = "95, 209, 181" }: { reduced: boolean; color?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext("2d")!;
    let w = 0;
    let h = 0;
    let dpr = 1;
    const mouse = { x: -9999, y: -9999, vx: 0, vy: 0 };
    const N = reduced ? 0 : Math.min(1400, Math.floor((window.innerWidth * window.innerHeight) / 900));
    const P = new Float32Array(N * 3); // x, y, age

    const resize = () => {
      dpr = Math.min(2, window.devicePixelRatio || 1);
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "rgba(17, 22, 21, 1)";
      ctx.fillRect(0, 0, w, h);
      for (let i = 0; i < N; i++) {
        P[i * 3] = Math.random() * w;
        P[i * 3 + 1] = Math.random() * h;
        P[i * 3 + 2] = Math.random() * 200;
      }
    };

    // Smooth pseudo-flow: sum of sines gives a divergence-light, jet-like field.
    const field = (x: number, y: number, t: number) => {
      const s = 0.0032;
      let u = Math.sin(y * s * 1.3 + t * 0.21) + 0.6 * Math.sin((x + y) * s * 0.7 - t * 0.13) + 0.9;
      let v = Math.cos(x * s * 1.1 - t * 0.17) * 0.7 + 0.35 * Math.sin(y * s * 2.1 + t * 0.11);
      const dx = x - mouse.x;
      const dy = y - mouse.y;
      const d2 = dx * dx + dy * dy;
      const k = Math.exp(-d2 / 16000);
      u += (-dy / 60) * k * 3 + mouse.vx * k * 0.08;
      v += (dx / 60) * k * 3 + mouse.vy * k * 0.08;
      return [u, v];
    };

    let raf = 0;
    let t = 0;
    const tick = () => {
      t += 0.016;
      ctx.fillStyle = "rgba(17, 22, 21, 0.075)";
      ctx.fillRect(0, 0, w, h);
      ctx.lineWidth = 1;
      ctx.strokeStyle = `rgba(${color}, 0.55)`;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const x = P[i * 3];
        const y = P[i * 3 + 1];
        const [u, v] = field(x, y, t);
        const nx = x + u * 1.2;
        const ny = y + v * 1.2;
        ctx.moveTo(x, y);
        ctx.lineTo(nx, ny);
        P[i * 3] = nx;
        P[i * 3 + 1] = ny;
        P[i * 3 + 2] += 1;
        if (nx < -10 || nx > w + 10 || ny < -10 || ny > h + 10 || P[i * 3 + 2] > 260) {
          P[i * 3] = Math.random() * w * 0.3 - 10;
          P[i * 3 + 1] = Math.random() * h;
          P[i * 3 + 2] = 0;
          if (Math.random() < 0.6) P[i * 3] = Math.random() * w;
        }
      }
      ctx.stroke();
      mouse.vx *= 0.9;
      mouse.vy *= 0.9;
      raf = requestAnimationFrame(tick);
    };

    const onMove = (e: PointerEvent) => {
      const r = canvas.getBoundingClientRect();
      const x = e.clientX - r.left;
      const y = e.clientY - r.top;
      if (mouse.x > -9000) {
        mouse.vx = x - mouse.x;
        mouse.vy = y - mouse.y;
      }
      mouse.x = x;
      mouse.y = y;
    };
    const onLeave = () => {
      mouse.x = mouse.y = -9999;
    };

    resize();
    window.addEventListener("resize", resize);
    canvas.parentElement?.addEventListener("pointermove", onMove);
    canvas.parentElement?.addEventListener("pointerleave", onLeave);
    if (!reduced) raf = requestAnimationFrame(tick);
    else {
      // Static rendering of the field as short strokes.
      ctx.strokeStyle = `rgba(${color}, 0.35)`;
      ctx.beginPath();
      for (let y = 10; y < h; y += 18)
        for (let x = 10; x < w; x += 18) {
          const [u, v] = field(x, y, 0);
          ctx.moveTo(x, y);
          ctx.lineTo(x + u * 6, y + v * 6);
        }
      ctx.stroke();
    }
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
      canvas.parentElement?.removeEventListener("pointermove", onMove);
      canvas.parentElement?.removeEventListener("pointerleave", onLeave);
    };
  }, [reduced, color]);

  return <canvas ref={ref} className="flow-canvas" aria-hidden />;
}
