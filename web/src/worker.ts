/// <reference lib="webworker" />

import {
  clearCachedWeights,
  getCachedWeights,
  putCachedWeights,
  sha256Hex,
} from './indexedDbCache';
import { computeSimulatedPose } from './layoutMode';
import { DEFAULT_WEIGHTS_CACHE_KEY, ESTIMATED_WEIGHTS_F16_BYTES } from './presets';
import type {
  EnginePrecision,
  RelocalizeResult,
  TrackResult,
  WeightLoadSource,
  WorkerInitProgress,
  WorkerMethod,
  WorkerProgressMessage,
  WorkerRequest,
  WorkerResponse,
  WorkerResponseMap,
} from './types';
import {
  isCacheMetadataFresh,
  isValidSafetensorsHeader,
  resolveWorkerAssetUrl,
} from './weightUtils';
import type { RemoteWeightMetadata } from './weightUtils';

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

// Optional dynamic glob imports so static web builds compile even if wasm-pack
// outputs are absent, while loading the native Burn WASM engine automatically
// whenever built into `web/src/wasm/`.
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

function emitProgress(reqId: number, progress: WorkerInitProgress): void {
  const msg: WorkerProgressMessage = { type: 'progress', id: reqId, progress };
  self.postMessage(msg);
}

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

async function fetchRemoteHeadMetadata(url: string): Promise<RemoteWeightMetadata | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2500);
  try {
    const resp = await fetch(url, {
      method: 'HEAD',
      cache: 'no-cache',
      signal: controller.signal,
    });
    if (!resp.ok) return null;
    const contentLengthHeader = resp.headers.get('content-length');
    const parsedLength = contentLengthHeader ? Number(contentLengthHeader) : null;
    return {
      etag: resp.headers.get('etag'),
      lastModified: resp.headers.get('last-modified'),
      contentLength:
        typeof parsedLength === 'number' && Number.isFinite(parsedLength) && parsedLength > 0
          ? parsedLength
          : null,
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

interface DownloadedWeights {
  buffer: ArrayBuffer;
  url: string;
  etag?: string;
  lastModified?: string;
}

async function downloadWeightsStreaming(
  url: string,
  reqId: number,
): Promise<DownloadedWeights> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Model weights unavailable (HTTP ${resp.status})`);
  }

  const contentType = (resp.headers.get('content-type') ?? '').toLowerCase();
  if (contentType.includes('text/html')) {
    throw new Error('Model weights URL returned HTML instead of safetensors');
  }

  const etag = resp.headers.get('etag') ?? undefined;
  const lastModified = resp.headers.get('last-modified') ?? undefined;
  const contentLengthHeader = resp.headers.get('content-length');
  const contentLength = contentLengthHeader ? Number(contentLengthHeader) : 0;
  const reportedTotal =
    Number.isFinite(contentLength) && contentLength > 0
      ? contentLength
      : ESTIMATED_WEIGHTS_F16_BYTES;

  emitProgress(reqId, {
    phase: 'download',
    loadedBytes: 0,
    totalBytes: reportedTotal,
    source: 'network',
    detail: '下載模型權重 (LingBot-ViT-S)',
  });

  if (!resp.body) {
    const buffer = await resp.arrayBuffer();
    emitProgress(reqId, {
      phase: 'download',
      loadedBytes: buffer.byteLength,
      totalBytes: buffer.byteLength,
      source: 'network',
      detail: '下載完成',
    });
    return { buffer, url, etag, lastModified };
  }

  const reader = resp.body.getReader();
  let lastEmitMs = 0;

  // When Content-Length is known, write directly into a single pre-allocated buffer
  // to avoid doubling peak RAM on mobile devices.
  if (Number.isFinite(contentLength) && contentLength > 0) {
    const out = new Uint8Array(contentLength);
    let offset = 0;
    let overflowChunks: Uint8Array[] | null = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;

      if (!overflowChunks && offset + value.byteLength <= out.byteLength) {
        out.set(value, offset);
        offset += value.byteLength;
      } else {
        if (!overflowChunks) {
          overflowChunks = [out.subarray(0, offset)];
        }
        overflowChunks.push(value);
        offset += value.byteLength;
      }

      const now = performance.now();
      if (now - lastEmitMs >= 65) {
        lastEmitMs = now;
        emitProgress(reqId, {
          phase: 'download',
          loadedBytes: offset,
          totalBytes: Math.max(reportedTotal, offset),
          source: 'network',
          detail: '下載模型權重 (LingBot-ViT-S)',
        });
      }
    }

    let finalBuffer: ArrayBuffer;
    if (overflowChunks) {
      const merged = new Uint8Array(offset);
      let pos = 0;
      for (const chunk of overflowChunks) {
        merged.set(chunk, pos);
        pos += chunk.byteLength;
      }
      finalBuffer = merged.buffer;
    } else if (offset === out.byteLength) {
      finalBuffer = out.buffer;
    } else {
      finalBuffer = out.slice(0, offset).buffer;
    }

    emitProgress(reqId, {
      phase: 'download',
      loadedBytes: finalBuffer.byteLength,
      totalBytes: finalBuffer.byteLength,
      source: 'network',
      detail: '下載完成',
    });
    return { buffer: finalBuffer, url, etag, lastModified };
  }

  // Fallback for responses without Content-Length (e.g. chunked transfer)
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value || value.byteLength === 0) continue;
    chunks.push(value);
    loaded += value.byteLength;

    const now = performance.now();
    if (now - lastEmitMs >= 65) {
      lastEmitMs = now;
      emitProgress(reqId, {
        phase: 'download',
        loadedBytes: loaded,
        totalBytes: Math.max(reportedTotal, loaded),
        source: 'network',
        detail: '下載模型權重 (LingBot-ViT-S)',
      });
    }
  }

  const merged = new Uint8Array(loaded);
  let pos = 0;
  for (const chunk of chunks) {
    merged.set(chunk, pos);
    pos += chunk.byteLength;
  }

  emitProgress(reqId, {
    phase: 'download',
    loadedBytes: merged.byteLength,
    totalBytes: merged.byteLength,
    source: 'network',
    detail: '下載完成',
  });
  return { buffer: merged.buffer, url, etag, lastModified };
}

async function handleInit(
  reqId: number,
  payload: WorkerRequest<'init'>['payload'],
): Promise<WorkerResponseMap['init']> {
  const preferF16 = payload.preferF16 ?? true;
  const appBaseUrl = payload.appBaseUrl;
  const cacheKey = payload.cacheKey ?? DEFAULT_WEIGHTS_CACHE_KEY;
  const forceRefresh = payload.forceRefresh ?? false;

  const rawUrls =
    payload.modelUrls && payload.modelUrls.length > 0
      ? payload.modelUrls
      : [payload.modelUrl ?? './models/lingbot_vits_f16.safetensors'];
  const candidateUrls = rawUrls.map((u) => resolveWorkerAssetUrl(u, appBaseUrl));

  try {
    emitProgress(reqId, {
      phase: 'wasm',
      detail: '載入 WASM 引擎模組...',
    });

    const jsLoader = wasmJsModules['./wasm/web_engine.js'];
    const binLoader = wasmBinModules['./wasm/web_engine_bg.wasm'];
    if (!jsLoader || !binLoader) {
      throw new Error('WASM engine bundle not included in static build');
    }

    if (!engine || !wasmMemory) {
      const [wasmMod, rawWasmUrl] = await Promise.all([jsLoader(), binLoader()]);
      const resolvedWasmUrl = resolveWorkerAssetUrl(rawWasmUrl, appBaseUrl);
      const initOutput = await wasmMod.default({ module_or_path: resolvedWasmUrl });
      wasmMemory = initOutput.memory;
      engine = await wasmMod.WebPoseEngine.init();
      allocatedW = 0;
      allocatedH = 0;
    }
    usingMock = false;

    if (forceRefresh) {
      await clearCachedWeights(cacheKey);
    }

    // 1. Try IndexedDB weight cache first (validated with header + SHA-256 + HEAD metadata)
    let weightBuf: ArrayBuffer | null = null;
    let weightSource: WeightLoadSource = 'none';
    let loadedUrl = candidateUrls[0];
    let downloadedMeta: { etag?: string; lastModified?: string; sha256: string } | null = null;

    if (!forceRefresh) {
      emitProgress(reqId, {
        phase: 'cache',
        detail: '檢查本機權重快取...',
      });
      const cached = await getCachedWeights(cacheKey);
      if (cached) {
        const cachedBytes = new Uint8Array(cached.bytes);
        if (isValidSafetensorsHeader(cachedBytes)) {
          const [actualHash, remoteMeta] = await Promise.all([
            sha256Hex(cached.bytes),
            fetchRemoteHeadMetadata(candidateUrls[0]),
          ]);
          if (actualHash === cached.sha256 && isCacheMetadataFresh(cached, remoteMeta)) {
            weightBuf = cached.bytes;
            weightSource = 'indexeddb';
            loadedUrl = cached.url;
          }
        }
      }
    }

    // 2. Otherwise stream-download from candidate URLs in order
    if (!weightBuf) {
      const errors: string[] = [];
      for (const url of candidateUrls) {
        try {
          const downloaded = await downloadWeightsStreaming(url, reqId);
          const bytes = new Uint8Array(downloaded.buffer);
          if (!isValidSafetensorsHeader(bytes)) {
            throw new Error('Downloaded weights failed safetensors validation');
          }
          const sha256 = await sha256Hex(downloaded.buffer);
          weightBuf = downloaded.buffer;
          weightSource = 'network';
          loadedUrl = downloaded.url;
          downloadedMeta = {
            etag: downloaded.etag,
            lastModified: downloaded.lastModified,
            sha256,
          };
          break;
        } catch (err) {
          errors.push(`${url}: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
      if (!weightBuf) {
        throw new Error(errors.join(' | ') || 'Model weights unavailable');
      }
    }

    const weightBytes = weightBuf.byteLength;
    emitProgress(reqId, {
      phase: 'init',
      loadedBytes: weightBytes,
      totalBytes: weightBytes,
      source: weightSource,
      detail:
        weightSource === 'indexeddb'
          ? '已從快取載入權重，正在初始化推論引擎...'
          : '正在解析權重並初始化 WebGPU / WASM SIMD 引擎...',
    });

    const bytesView = new Uint8Array(weightBuf);
    const rawPrecision = engine.load_weights(bytesView, preferF16);
    const precision = normalizePrecision(rawPrecision);

    // Persist freshly downloaded weights into IndexedDB before dropping JS ArrayBuffer reference.
    if (weightSource === 'network' && downloadedMeta && weightBuf) {
      await putCachedWeights(cacheKey, {
        url: loadedUrl,
        etag: downloadedMeta.etag,
        lastModified: downloadedMeta.lastModified,
        byteLength: weightBytes,
        sha256: downloadedMeta.sha256,
        bytes: weightBuf,
      });
    }

    // Immediately drop ArrayBuffer reference to minimize mobile peak RAM.
    weightBuf = null;

    const backendInfo =
      typeof engine.backend_info === 'function' ? engine.backend_info() : undefined;

    emitProgress(reqId, {
      phase: 'ready',
      loadedBytes: weightBytes,
      totalBytes: weightBytes,
      source: weightSource,
      detail: `${precision} 就緒`,
    });

    return {
      precision,
      usingMock: false,
      backendInfo,
      weightSource,
      weightBytes,
      loadedUrl,
    };
  } catch (err) {
    const initError = err instanceof Error ? err.message : String(err);
    engine = null;
    wasmMemory = null;
    usingMock = true;
    emitProgress(reqId, {
      phase: 'fallback',
      detail: initError,
      source: 'none',
    });
    return {
      precision: 'mock',
      usingMock: true,
      initError,
      weightSource: 'none',
    };
  }
}

async function dispatch<M extends WorkerMethod>(
  req: WorkerRequest<M>,
): Promise<WorkerResponse<M>['result']> {
  switch (req.method) {
    case 'init': {
      const p = req.payload as WorkerRequest<'init'>['payload'];
      return (await handleInit(req.id, p)) as WorkerResponse<M>['result'];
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
