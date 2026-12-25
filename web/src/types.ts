export type TrackingState = 'INIT' | 'TRACKING' | 'LOST';

export type EnginePrecision = 'webgpu-f16' | 'webgpu-f32' | 'wasm-simd-f32' | 'mock';

export type WeightLoadSource = 'indexeddb' | 'network' | 'none';

export type InitProgressPhase = 'wasm' | 'cache' | 'download' | 'init' | 'ready' | 'fallback';

export interface WorkerInitProgress {
  phase: InitProgressPhase;
  loadedBytes?: number;
  totalBytes?: number;
  detail?: string;
  source?: WeightLoadSource;
}

export type UnitScale = 'mm' | 'cm' | 'm';

export const UNIT_SCALE_FACTORS: Record<UnitScale, number> = {
  mm: 0.001,
  cm: 0.01,
  m: 1.0,
};

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface RelocalizeResult {
  state: TrackingState;
  r_gl: number[];
  t_gl: number[];
  r_cv: number[];
  t_cv: number[];
  inliers: number;
  total_matches: number;
  vit_ms: number;
  pnp_ms: number;
  points_2d?: number[];
}

export interface TrackResult {
  state: TrackingState;
  needs_reloc: boolean;
  r_gl: number[];
  t_gl: number[];
  inliers: number;
  inlier_ratio: number;
  track_ms: number;
  points_2d?: number[];
}

export interface TemplateViewEntry {
  tokens: Float32Array; // length = numValid * 384
  points3d: Float32Array; // length = numValid * 3
  numValid: number;
}

export interface TemplateBankCache {
  key: string;
  modelHash: string;
  unitScale: UnitScale;
  createdAt: number;
  views: TemplateViewEntry[];
}

export interface WorkerRequestMap {
  init: {
    modelUrl?: string;
    modelUrls?: string[];
    appBaseUrl?: string;
    preferF16?: boolean;
    cacheKey?: string;
    forceRefresh?: boolean;
  };
  extract_template_patches: { roiRgba: Uint8ClampedArray | Uint8Array };
  extract_template_patches_batch: { batchRgba: Uint8Array; batchSize: number };
  clear_templates: Record<string, never>;
  add_template_view: { tokens: Float32Array; points3d: Float32Array; numValid: number };
  relocalize_from_buffer: {
    rgba: Uint8Array;
    width: number;
    height: number;
    roiX: number;
    roiY: number;
    roiSize: number;
    fx: number;
    fy: number;
    cx: number;
    cy: number;
  };
  track_frame_from_buffer: {
    rgba: Uint8Array;
    width: number;
    height: number;
    dtSec: number;
    fx: number;
    fy: number;
    cx: number;
    cy: number;
  };
}

export interface WorkerResponseMap {
  init: {
    precision: EnginePrecision;
    usingMock: boolean;
    backendInfo?: string;
    initError?: string;
    weightSource?: WeightLoadSource;
    weightBytes?: number;
    loadedUrl?: string;
  };
  extract_template_patches: { tokens: Float32Array };
  extract_template_patches_batch: { tokens: Float32Array };
  clear_templates: { ok: true };
  add_template_view: { ok: true };
  relocalize_from_buffer: RelocalizeResult;
  track_frame_from_buffer: TrackResult;
}

export type WorkerMethod = keyof WorkerRequestMap;

export interface WorkerRequest<M extends WorkerMethod = WorkerMethod> {
  id: number;
  method: M;
  payload: WorkerRequestMap[M];
}

export interface WorkerResponse<M extends WorkerMethod = WorkerMethod> {
  id: number;
  ok: boolean;
  result?: WorkerResponseMap[M];
  error?: string;
}

export interface WorkerProgressMessage {
  type: 'progress';
  id: number;
  progress: WorkerInitProgress;
}

export type WorkerOutboundMessage = WorkerResponse | WorkerProgressMessage;

export interface AutotestResult {
  passed: boolean;
  consoleErrors: number;
  templateCount: number;
  templateBuildMs: number;
  relocCycles: number;
  relocLatenciesMs: number[];
  avgRelocMs: number;
  p95RelocMs: number;
  trackCycles: number;
  avgTrackMs: number;
  memoryBeforeBytes: number | null;
  memoryAfterBytes: number | null;
  memoryDeltaBytes: number | null;
  precision: string;
  usingMock: boolean;
  error?: string;
}

declare global {
  interface Window {
    __AUTOTEST_RESULT__?: AutotestResult;
    __EXPORT_PRESET_TEMPLATES__?: () => Promise<Record<string, string>>;
  }
}
