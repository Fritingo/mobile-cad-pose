/// <reference lib="webworker" />

import { computeSimulatedPose } from './layoutMode';
import type {
  EnginePrecision,
  RelocalizeResult,
  TrackResult,
  WorkerMethod,
  WorkerRequest,
  WorkerResponse,
} from './types';

interface WasmMemory {
  buffer: ArrayBuffer;
}

interface WasmPoseEngineInstance {
  alloc_frame_buffer(width: number, height: number): number;
  rgba_buffer_ptr(): number;
  load_weights(bytes: Uint8Array, preferF16: boolean): string;
  backend_info?: () => string;
  extract_template_patches(rgba: Uint8Array): Promise<Float32Array>;
  extract_template_patches_batch?: (rgba: Uint8Array, n: number) => Promise<Float32Array>;
  clear_templates(): void;
  add_template_view(tokens: Float32Array, points3d: Float32Array, numValid: number): void;
  relocalize_from_buffer(
    roiX: number,
    roiY: number,
    roiSize: number,
    fx: number,
    fy: number,
    cx: number,
    cy: number,
  ): Promise<RelocalizeResult>;
  track_frame_from_buffer(
    dtSec: number,
    fx: number,
    fy: number,
    cx: number,
    cy: number,
  ): TrackResult;
}

interface WasmModuleExports {
  default: (opts: { module_or_path: string }) => Promise<{ memory: WasmMemory }>;
  WebPoseEngine: {
    init: () => Promise<WasmPoseEngineInstance>;
  };
}

// Optional dynamic glob imports so static web builds (such as GitHub Pages)
// compile and run smoothly when Rust wasm-pack outputs are absent, while
// loading the native Burn WASM engine automatically whenever built.
const wasmJsModules = import.meta.glob<WasmModuleExports>('./wasm/web_engine.js');
const wasmBinModules = import.meta.glob<string>('./wasm/web_engine_bg.wasm', {
  query: '?url',
  import: 'default',
});

let engine: WasmPoseEngineInstance | null = null;
let wasmMemory: WasmMemory | null = null;
let usingMock = false;
let allocatedW = 0;
let allocatedH = 0;
let mockTemplateCount = 0;
let simClockSec = 0;

function ensureFrameBuffer(rgba: Uint8Array, width: number, height: number): void {
  if (!engine || !wasmMemory) return;
  let ptr: number;
  if (width !== allocatedW || height !== allocatedH) {
    ptr = engine.alloc_frame_buffer(width, height);
    allocatedW = width;
    allocatedH = height;
  } else {
    ptr = engine.rgba_buffer_ptr();
  }
  const view = new Uint8Array(wasmMemory.buffer, ptr, width * height * 4);
  view.set(rgba);
}

function makeMockTokens(): Float32Array {
  const out = new Float32Array(196 * 384);
  for (let p = 0; p < 196; p++) {
    let normSq = 0;
    const base = p * 384;
    for (let d = 0; d < 384; d++) {
      const v = Math.sin((p + 1) * 0.13 + (d + 1) * 0.07);
      out[base + d] = v;
      normSq += v * v;
    }
    const invNorm = 1 / (Math.sqrt(normSq) || 1);
    for (let d = 0; d < 384; d++) {
      out[base + d] *= invNorm;
    }
  }
  return out;
}

function normalizePrecision(raw: string): EnginePrecision {
  if (raw === 'webgpu-f16' || raw === 'webgpu-f32' || raw === 'wasm-simd-f32' || raw === 'mock') {
    return raw;
  }
  if (raw === 'f16') return 'webgpu-f16';
  if (raw === 'f32') return 'webgpu-f32';
  return 'wasm-simd-f32';
}

async function handleInit(
  modelUrl: string,
  preferF16: boolean,
): Promise<{
  precision: EnginePrecision;
  usingMock: boolean;
  backendInfo?: string;
  initError?: string;
}> {
  try {
    const jsLoader = wasmJsModules['./wasm/web_engine.js'];
    const binLoader = wasmBinModules['./wasm/web_engine_bg.wasm'];
    if (!jsLoader || !binLoader) {
      throw new Error('WASM engine bundle not included in static build');
    }

    const [wasmMod, wasmUrl] = await Promise.all([jsLoader(), binLoader()]);
    const initOutput = await wasmMod.default({ module_or_path: wasmUrl });
    wasmMemory = initOutput.memory;
    engine = await wasmMod.WebPoseEngine.init();
    usingMock = false;

    const resolvedUrl = new URL(modelUrl, self.location.href).toString();
    const resp = await fetch(resolvedUrl);
    if (!resp.ok) {
      throw new Error(`Model weights unavailable (${resp.status})`);
    }
    let buf: ArrayBuffer | null = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    const rawPrecision = engine.load_weights(bytes, preferF16);
    const precision = normalizePrecision(rawPrecision);
    // Immediately drop the ArrayBuffer reference to minimize mobile peak RAM.
    buf = null;

    const backendInfo =
      typeof engine.backend_info === 'function' ? engine.backend_info() : undefined;

    return { precision, usingMock: false, backendInfo };
  } catch (err) {
    const initError = err instanceof Error ? err.message : String(err);
    engine = null;
    wasmMemory = null;
    usingMock = true;
    return { precision: 'mock', usingMock: true, initError };
  }
}

async function dispatch<M extends WorkerMethod>(req: WorkerRequest<M>): Promise<WorkerResponse<M>['result']> {
  switch (req.method) {
    case 'init': {
      const p = req.payload as WorkerRequest<'init'>['payload'];
      return (await handleInit(
        p.modelUrl ?? './models/lingbot_vits_f16.safetensors',
        p.preferF16 ?? true,
      )) as WorkerResponse<M>['result'];
    }
    case 'extract_template_patches': {
      const p = req.payload as WorkerRequest<'extract_template_patches'>['payload'];
      const bytes = p.roiRgba instanceof Uint8Array ? p.roiRgba : new Uint8Array(p.roiRgba);
      if (engine && !usingMock) {
        const tokens = await engine.extract_template_patches(bytes);
        return { tokens } as WorkerResponse<M>['result'];
      }
      return { tokens: makeMockTokens() } as WorkerResponse<M>['result'];
    }
    case 'extract_template_patches_batch': {
      const p = req.payload as WorkerRequest<'extract_template_patches_batch'>['payload'];
      const bytes = p.batchRgba instanceof Uint8Array ? p.batchRgba : new Uint8Array(p.batchRgba);
      const batchSize = Math.max(1, p.batchSize);
      const singleViewBytes = 224 * 224 * 4;
      const singleViewTokens = 196 * 384;
      if (engine && !usingMock) {
        if (typeof engine.extract_template_patches_batch === 'function') {
          const tokens = await engine.extract_template_patches_batch(bytes, batchSize);
          return { tokens } as WorkerResponse<M>['result'];
        }
        const out = new Float32Array(batchSize * singleViewTokens);
        for (let i = 0; i < batchSize; i++) {
          const slice = bytes.subarray(i * singleViewBytes, (i + 1) * singleViewBytes);
          const viewTokens = await engine.extract_template_patches(slice);
          out.set(viewTokens, i * singleViewTokens);
        }
        return { tokens: out } as WorkerResponse<M>['result'];
      }
      const out = new Float32Array(batchSize * singleViewTokens);
      const mock = makeMockTokens();
      for (let i = 0; i < batchSize; i++) {
        out.set(mock, i * singleViewTokens);
      }
      return { tokens: out } as WorkerResponse<M>['result'];
    }
    case 'clear_templates': {
      if (engine && !usingMock) {
        engine.clear_templates();
      }
      mockTemplateCount = 0;
      return { ok: true } as WorkerResponse<M>['result'];
    }
    case 'add_template_view': {
      const p = req.payload as WorkerRequest<'add_template_view'>['payload'];
      if (engine && !usingMock) {
        engine.add_template_view(p.tokens, p.points3d, p.numValid);
      }
      mockTemplateCount += 1;
      return { ok: true } as WorkerResponse<M>['result'];
    }
    case 'relocalize_from_buffer': {
      const p = req.payload as WorkerRequest<'relocalize_from_buffer'>['payload'];
      if (engine && !usingMock) {
        ensureFrameBuffer(p.rgba, p.width, p.height);
        const res = await engine.relocalize_from_buffer(
          p.roiX,
          p.roiY,
          p.roiSize,
          p.fx,
          p.fy,
          p.cx,
          p.cy,
        );
        return res as WorkerResponse<M>['result'];
      }
      const t0 = performance.now();
      const sim = computeSimulatedPose(simClockSec, p.width, p.height, p.fx, p.fy, p.cx, p.cy);
      const res: RelocalizeResult = {
        state: mockTemplateCount > 0 ? 'TRACKING' : 'INIT',
        r_gl: sim.rGl,
        t_gl: sim.tGl,
        r_cv: sim.rCv,
        t_cv: sim.tCv,
        inliers: mockTemplateCount > 0 ? sim.inliers : 0,
        total_matches: mockTemplateCount > 0 ? 18 : 0,
        vit_ms: Math.max(0.4, performance.now() - t0),
        pnp_ms: 0.3,
        points_2d: mockTemplateCount > 0 ? sim.points2d : [],
      };
      return res as WorkerResponse<M>['result'];
    }
    case 'track_frame_from_buffer': {
      const p = req.payload as WorkerRequest<'track_frame_from_buffer'>['payload'];
      if (engine && !usingMock) {
        ensureFrameBuffer(p.rgba, p.width, p.height);
        const res = engine.track_frame_from_buffer(p.dtSec, p.fx, p.fy, p.cx, p.cy);
        return res as WorkerResponse<M>['result'];
      }
      const t0 = performance.now();
      simClockSec += Math.min(Math.max(p.dtSec, 0.005), 0.1);
      const sim = computeSimulatedPose(simClockSec, p.width, p.height, p.fx, p.fy, p.cx, p.cy);
      const res: TrackResult = {
        state: mockTemplateCount > 0 ? 'TRACKING' : 'INIT',
        needs_reloc: false,
        r_gl: sim.rGl,
        t_gl: sim.tGl,
        inliers: mockTemplateCount > 0 ? sim.inliers : 0,
        inlier_ratio: mockTemplateCount > 0 ? sim.inlierRatio : 0,
        track_ms: Math.max(0.2, performance.now() - t0),
        points_2d: mockTemplateCount > 0 ? sim.points2d : [],
      };
      return res as WorkerResponse<M>['result'];
    }
    default:
      throw new Error(`Unknown worker method: ${String(req.method)}`);
  }
}

let dispatchQueue: Promise<void> = Promise.resolve();

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  dispatchQueue = dispatchQueue.then(async () => {
    try {
      const result = await dispatch(req);
      const resp: WorkerResponse = { id: req.id, ok: true, result };
      self.postMessage(resp);
    } catch (err) {
      const resp: WorkerResponse = {
        id: req.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      };
      self.postMessage(resp);
    }
  });
};
