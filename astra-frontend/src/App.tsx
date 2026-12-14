import { lazy, Suspense, useEffect, useLayoutEffect, useRef } from "react";
import { Route, Routes, useLocation, Outlet } from "react-router";
import Lenis from "lenis";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { Header } from "./components/Header";
import { Footer } from "./components/Footer";
import { useReducedMotion } from "./api/hooks";
import { useGlobalReveal } from "./components/motion";

gsap.registerPlugin(ScrollTrigger);

const Home = lazy(() => import("./pages/Home"));
const Studio = lazy(() => import("./pages/Studio"));
const Demo = lazy(() => import("./pages/Demo"));
const Results = lazy(() => import("./pages/Results"));
const Methods = lazy(() => import("./pages/Methods"));
const About = lazy(() => import("./pages/About"));
const Legal = lazy(() => import("./pages/Legal"));
const NotFound = lazy(() => import("./pages/NotFound"));

const THEME: Record<string, string> = {
  "/": "home",
  "/studio": "studio",
  "/demo": "demo",
  "/results": "results",
  "/methods": "methods",
  "/about": "about",
  "/privacy": "about",
  "/terms": "about",
};
const TITLE: Record<string, string> = {
  "/": "ASTRA: rebuilding the minutes between satellite scans",
  "/studio": "Studio | ASTRA",
  "/demo": "Demo scenes | ASTRA",
  "/results": "Results | ASTRA",
  "/methods": "Methods | ASTRA",
  "/about": "Data and credits | ASTRA",
  "/privacy": "Privacy Policy | ASTRA",
  "/terms": "Terms and Conditions | ASTRA",
};

let lenisInstance: Lenis | null = null;
export const getLenis = () => lenisInstance;

function useSmoothScroll(reduced: boolean) {
  useEffect(() => {
    if (reduced) return;
    const lenis = new Lenis({ duration: 1.1, smoothWheel: true, wheelMultiplier: 0.9 });
    lenisInstance = lenis;
    if (import.meta.env.DEV) (window as unknown as { __lenis: Lenis }).__lenis = lenis;
    lenis.on("scroll", ScrollTrigger.update);
    const tick = (time: number) => lenis.raf(time * 1000);
    gsap.ticker.add(tick);
    gsap.ticker.lagSmoothing(0);
    return () => {
      gsap.ticker.remove(tick);
      lenis.destroy();
      lenisInstance = null;
    };
  }, [reduced]);
}

/** Cursor position shown in the frame corners, like an instrument readout. */
function CornerCoords() {
  const x = useRef<HTMLSpanElement>(null);
  const y = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const on = (e: PointerEvent) => {
      if (x.current) x.current.textContent = `X: ${e.clientX}`;
      if (y.current) y.current.textContent = `Y: ${e.clientY}`;
    };
    window.addEventListener("pointermove", on, { passive: true });
    return () => window.removeEventListener("pointermove", on);
  }, []);
  return (
    <>
      <span className="coords-corner l" ref={x} aria-hidden>
        X: 0
      </span>
      <span className="coords-corner r" ref={y} aria-hidden>
        Y: 0
      </span>
    </>
  );
}

function Shell() {
  const loc = useLocation();
  const reduced = useReducedMotion();
  const veil = useRef<HTMLDivElement>(null);
  const first = useRef(true);
  useSmoothScroll(reduced);
  useGlobalReveal(loc.pathname);

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = THEME[loc.pathname] ?? "home";
    document.title = TITLE[loc.pathname] ?? "ASTRA";
    const lenis = getLenis();
    if (lenis) lenis.scrollTo(0, { immediate: true });
    else window.scrollTo(0, 0);
    requestAnimationFrame(() => ScrollTrigger.refresh());

    if (first.current) {
      first.current = false;
      return;
    }
    if (reduced || !veil.current) return;
    // Page change: a veil in the new page's ground colour lifts away.
    const tw = gsap.fromTo(
      veil.current,
      { scaleY: 1, transformOrigin: "50% 0%" },
      { scaleY: 0, duration: 0.75, ease: "power3.inOut" },
    );
    return () => {
      tw.kill();
    };
  }, [loc.pathname, reduced]);

  return (
    <>
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <div className="grain" aria-hidden />
      <CornerCoords />
      <Header />
      <div ref={veil} className="route-veil" aria-hidden />
      <main id="main">
        <Suspense fallback={<div className="page" aria-busy="true" />}>
          <Outlet />
        </Suspense>
      </main>
      <Footer />
    </>
  );
}

export default function App() {
  return (
    <Routes>
      <Route element={<Shell />}>
        <Route index element={<Home />} />
        <Route path="studio" element={<Studio />} />
        <Route path="demo" element={<Demo />} />
        <Route path="results" element={<Results />} />
        <Route path="methods" element={<Methods />} />
        <Route path="about" element={<About />} />
        <Route path="privacy" element={<Legal doc="privacy" />} />
        <Route path="terms" element={<Legal doc="terms" />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
