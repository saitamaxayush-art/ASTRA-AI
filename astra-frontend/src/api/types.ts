// Types mirror docs/FRONTEND_HANDOFF.md and the recorded responses in
// docs/api_examples. Fields the backend may omit are optional.

export type FrameKind = "observed" | "reconstructed";
export type MethodKind = "baseline" | "classical" | "pretrained" | "trained";
export type MethodStatus = "ready" | "legacy" | "training" | "planned";
export type QualityStatus = "ok" | "ok_masked" | "bad_pixels" | "dropout";
export type BBox = [number, number, number, number]; // [y0, x0, y1, x1] native px

export interface MethodInfo {
  id: string;
  name: string;
  description: string;
  kind: MethodKind;
  status: MethodStatus;
  notes?: string;
  rife_version?: string;
  normalization?: { kelvin_min: number; kelvin_max: number; kelvin_span: number };
  training_days?: number;
  checkpoint_step?: number;
  best_val_rmse_k?: number;
  training_config?: Record<string, unknown>;
}

export interface Health {
  status: string;
  data_loaded: boolean;
  num_scenes: number;
  device: string;
  astra_device_env?: string;
  gpu_available: boolean;
  gpu_name: string | null;
  quality_summary?: Partial<Record<QualityStatus, number>>;
  models_loaded?: MethodInfo[];
  checkpoints_loaded?: Record<string, unknown>;
  ready_methods?: string[];
  cache_status?: { in_memory_entries: number; demo_cache_ready: boolean; demo_cache_entries: number };
}

export interface Scan {
  scan_index: number;
  hour_id: string;
  timestamp_start: string;
  quality_status: QualityStatus;
}

export interface Scene {
  id: string;
  date: string;
  hours: string[];
  scan_count: number;
  gaps_minutes: number[];
  scans: Scan[];
}

export interface ScenesResponse {
  total: number;
  scenes: Scene[];
}

export interface DemoScene {
  scene_category: string;
  scene_id: string;
  t0_scan: number;
  t1_scan: number;
  bbox: BBox;
  mean_motion_px: number;
  farneback_mse_t13?: number;
  note: string;
}

export interface DemoScenesResponse {
  note: string;
  methods: string[];
  t_values: number[];
  scenes: DemoScene[];
}

export interface GrayMapping {
  min_k: number;
  max_k: number;
  inverted: boolean;
  note?: string;
}

export interface ObservedFrame {
  kind: "observed";
  scene_scan_index: number;
  timestamp_start: string;
  min_kelvin: number;
  max_kelvin: number;
  valid_pixels: number;
  t?: number;
  true_t?: number;
  image?: string;
  display_mapping?: GrayMapping;
}

export interface RegionResponse {
  scene_id: string;
  bbox: BBox;
  bbox_size: [number, number];
  region_size: [number, number];
  n_pixels: number;
  units: string;
  data_range_kelvin: number;
  t0: ObservedFrame;
  t1: ObservedFrame;
  ground_truths: ObservedFrame[];
}

export interface Metrics {
  mse: number | null;
  rmse: number | null;
  mae: number | null;
  psnr_db: number | null;
  ssim: number | null;
  cold_pixel_rmse: number | null;
  cold_pixels_count?: number;
  cold_pixel_threshold_k?: number;
  n_pixels?: number;
  units?: string;
  data_range_kelvin?: number;
  reason?: string;
}

export interface ReconResult {
  kind: "reconstructed";
  method: string;
  model_version: string;
  t: number;
  cached: boolean;
  min_kelvin: number;
  max_kelvin: number;
  method_metadata?: Record<string, unknown> & { downscaled?: boolean; native_shape?: number[] };
  // The handoff calls this a boolean; the recorded response returns the
  // matched observed scan (object) or a falsy value.
  ground_truth_matched:
    | false
    | null
    | true
    | { kind: "observed"; scene_scan_index: number; timestamp_start: string; true_t: number };
  metrics: Metrics | null;
  confidence: {
    label: string;
    method?: string;
    mean: number;
    min: number;
    max: number;
    image?: string;
    display_mapping?: { min: number; max: number; colormap: string };
  } | null;
  residual: {
    units: string;
    min_error_k: number;
    max_error_k: number;
    mean_error_k: number;
    image?: string;
    display_mapping?: { min_k: number; max_k: number; colormap: string };
  } | null;
  spearman_confidence_error: number | null;
  image?: string;
  display_mapping?: GrayMapping;
}

export interface ReconstructResponse {
  scene_id: string;
  t0_scan: number;
  t1_scan: number;
  bbox: BBox;
  bbox_size: [number, number];
  region_size: [number, number];
  n_pixels: number;
  units: string;
  data_range_kelvin: number;
  results: ReconResult[];
}

export interface RegionRequest {
  scene_id: string;
  t0_scan: number;
  t1_scan: number;
  bbox: BBox;
  include_png?: boolean;
}

export interface ReconstructRequest extends RegionRequest {
  methods: string[];
  t_values: number[];
}

export interface ExportRequest {
  scene_id: string;
  t0_scan: number;
  t1_scan: number;
  bbox: BBox;
  method: string;
  t_values: number[];
  format: "gif" | "png" | "json";
}

export interface MeanStd {
  mean: number | null;
  std: number | null;
}

export interface BinSummary {
  n: number;
  mse: MeanStd;
  rmse: MeanStd;
  mae: MeanStd;
  psnr_db: MeanStd;
  ssim: MeanStd;
  cold_pixel_rmse: MeanStd;
  spearman_confidence_error: MeanStd;
}

export interface ResultSample {
  scene_id: string;
  crop_index: number;
  bbox: BBox;
  interval: string;
  t0_scan: number;
  t1_scan: number;
  gt_scan: number;
  t: number;
  motion_mag_px: number;
  motion_bin: string;
  method: string;
  model_version: string;
  mse: number | null;
  rmse: number | null;
  mae: number | null;
  psnr_db: number | null;
  ssim: number | null;
  cold_pixel_rmse: number | null;
  spearman_confidence_error: number | null;
}

export interface ResultsResponse {
  split: string;
  final: boolean;
  seed: number;
  created_at: string;
  units: string;
  data_range_kelvin: number;
  total_samples: number;
  provenance?: {
    python?: string;
    packages?: Record<string, string>;
    git_commit?: string;
    git_dirty?: boolean;
  };
  summary_by_method_and_motion_bin: Record<string, Record<string, BinSummary>>;
  samples: ResultSample[];
}
