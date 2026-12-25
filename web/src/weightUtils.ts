export interface RemoteWeightMetadata {
  etag?: string | null;
  lastModified?: string | null;
  contentLength?: number | null;
}

export interface CachedWeightMetadata {
  etag?: string;
  lastModified?: string;
  byteLength: number;
}

/**
 * Validate that a downloaded buffer looks like a genuine `.safetensors` archive:
 * - At least 1 MB (prevents HTML 404 fallback pages from being accepted)
 * - 8-byte little-endian header length `headerLen` within sensible bounds
 * - JSON header starts with `{`
 */
export function isValidSafetensorsHeader(bytes: Uint8Array, minBytes = 1_000_000): boolean {
  if (bytes.byteLength < Math.max(16, minBytes)) {
    return false;
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLenLo = dv.getUint32(0, true);
  const headerLenHi = dv.getUint32(4, true);
  if (headerLenHi !== 0) {
    return false;
  }
  if (headerLenLo < 2 || headerLenLo > 32 * 1024 * 1024) {
    return false;
  }
  if (8 + headerLenLo > bytes.byteLength) {
    return false;
  }
  return bytes[8] === 0x7b; // '{'
}

/**
 * Resolve a URL inside a bundled ES Web Worker.
 * Vite production builds with `base: './'` place the worker bundle under `assets/worker-<hash>.js`
 * while public files and `?url` assets may be expressed relative to the app root (`./models/...`
 * or `./assets/...`). Resolving relative `./` paths against `appBaseUrl` avoids `/assets/models/...` 404s.
 */
export function resolveWorkerAssetUrl(
  rawUrl: string,
  appBaseUrl?: string,
  workerHref?: string,
): string {
  if (/^(https?:|blob:|data:)/i.test(rawUrl)) {
    return rawUrl;
  }
  const fallbackBase =
    workerHref ?? (typeof self !== 'undefined' && self.location ? self.location.href : 'http://localhost/');
  if (rawUrl.startsWith('/')) {
    return new URL(rawUrl, appBaseUrl || fallbackBase).toString();
  }
  if (appBaseUrl && (rawUrl.startsWith('./') || rawUrl.startsWith('../'))) {
    return new URL(rawUrl, appBaseUrl).toString();
  }
  return new URL(rawUrl, fallbackBase).toString();
}

/**
 * Determine whether an IndexedDB-cached weight blob still matches remote HEAD headers.
 * Returns true if metadata matches or if remote metadata is unavailable (offline-friendly).
 */
export function isCacheMetadataFresh(
  cached: CachedWeightMetadata,
  remote: RemoteWeightMetadata | null,
): boolean {
  if (!remote) return true;
  if (
    typeof remote.contentLength === 'number' &&
    remote.contentLength > 0 &&
    remote.contentLength !== cached.byteLength
  ) {
    return false;
  }
  if (remote.etag && cached.etag && remote.etag !== cached.etag) {
    return false;
  }
  if (!remote.etag && remote.lastModified && cached.lastModified && remote.lastModified !== cached.lastModified) {
    return false;
  }
  return true;
}

export function formatBytesMb(bytes: number): string {
  const mb = Math.max(0, bytes) / (1024 * 1024);
  return `${mb.toFixed(1)} MB`;
}

export function formatEngineShortName(precision: string, loading = false): string {
  if (loading && (precision === '--' || !precision)) {
    return 'Loading...';
  }
  switch (precision) {
    case 'webgpu-f16':
      return 'WebGPU f16';
    case 'webgpu-f32':
      return 'WebGPU f32';
    case 'wasm-simd-f32':
      return 'WASM SIMD';
    case 'mock':
      return 'Sim Preview';
    default:
      return precision || '--';
  }
}

export function formatEngineLabel(
  precision: string,
  templateCount: number,
  loading = false,
): string {
  const short = formatEngineShortName(precision, loading);
  if (loading && (precision === '--' || !precision)) {
    return short;
  }
  return templateCount > 0 ? `${short} · ${templateCount}v` : short;
}
