import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, ApiError, dataMode, type DataMode } from "./client";

const noRetryOffline = (count: number, err: unknown) =>
  !(err instanceof ApiError && (err.kind === "offline" || err.status === 404 || err.status === 422)) && count < 1;

export const useHealth = () =>
  useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 20000, retry: false, staleTime: 15000 });

export const useMethods = () =>
  useQuery({ queryKey: ["methods"], queryFn: api.methods, retry: noRetryOffline, staleTime: 5 * 60_000 });

export const useScenes = () =>
  useQuery({ queryKey: ["scenes"], queryFn: api.scenes, retry: noRetryOffline, staleTime: 5 * 60_000 });

export const useDemoScenes = () =>
  useQuery({ queryKey: ["demo-scenes"], queryFn: api.demoScenes, retry: noRetryOffline, staleTime: 5 * 60_000 });

export const useResults = () =>
  useQuery({ queryKey: ["results"], queryFn: api.results, retry: noRetryOffline, staleTime: 10 * 60_000 });

/** Loads an observed full-disk preview image (object URL or data URI). */
export function usePreview(sceneId: string | null | undefined, scan = 0, size = 1024) {
  const q = useQuery({
    queryKey: ["preview", sceneId, scan, size],
    queryFn: () => api.previewImage(sceneId as string, scan, size),
    enabled: !!sceneId,
    retry: noRetryOffline,
    staleTime: Infinity,
    gcTime: 10 * 60_000,
  });
  return q;
}

/** Tracks whether the user asked for reduced motion. */
export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() =>
    typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

export function errorText(err: unknown): string {
  if (err instanceof ApiError) return err.detail;
  if (err instanceof Error) return err.message;
  return "Unknown error";
}

export function isOffline(err: unknown): boolean {
  return err instanceof ApiError && err.kind === "offline";
}

/** "live" when the backend answered, "sample" when using recorded responses, null while checking. */
export function useDataMode(): DataMode | null {
  const [m, setM] = useState<DataMode | null>(dataMode.current);
  useEffect(() => {
    if (dataMode.current) setM(dataMode.current);
    const off = dataMode.subscribe(setM);
    return () => {
      off();
    };
  }, []);
  return m;
}
