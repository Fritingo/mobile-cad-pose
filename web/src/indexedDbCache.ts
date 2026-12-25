import type { TemplateBankCache, TemplateViewEntry, UnitScale } from './types';

const DB_NAME = 'mobile-cad-pose-templates';
const DB_VERSION = 3;
const STORE_NAME = 'banks';
const WEIGHTS_STORE_NAME = 'weights';
export const CACHE_FORMAT_VERSION = 'v2-gray-tight';
export const WEIGHT_CACHE_VERSION = 'v1-safetensors';

export interface WeightCacheEntry {
  key: string;
  version: string;
  url: string;
  etag?: string;
  lastModified?: string;
  byteLength: number;
  sha256: string;
  savedAt: number;
  bytes: ArrayBuffer;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'key' });
      }
      if (!db.objectStoreNames.contains(WEIGHTS_STORE_NAME)) {
        db.createObjectStore(WEIGHTS_STORE_NAME, { keyPath: 'key' });
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
  });
}

export function makeCacheKey(modelHash: string, unitScale: UnitScale, precision: string): string {
  return `${CACHE_FORMAT_VERSION}::${modelHash}::${unitScale}::${precision}`;
}

export function makeWeightCacheKey(cacheId: string): string {
  return `${WEIGHT_CACHE_VERSION}::${cacheId}`;
}

export async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const hash = await crypto.subtle.digest('SHA-256', buffer);
    const bytes = new Uint8Array(hash);
    let hex = '';
    for (let i = 0; i < bytes.length; i++) {
      hex += bytes[i].toString(16).padStart(2, '0');
    }
    return hex;
  }
  // Fast fallback checksum for insecure contexts (sampled for multi-MB buffers)
  const bytes = new Uint8Array(buffer);
  let h = 2166136261 ^ bytes.byteLength;
  const stride = bytes.byteLength > 2 * 1024 * 1024 ? 64 : 1;
  for (let i = 0; i < bytes.length; i += stride) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619);
  }
  return `fnv-${bytes.byteLength.toString(16)}-${(h >>> 0).toString(16).padStart(8, '0')}`;
}

export async function getCachedTemplateBank(
  modelHash: string,
  unitScale: UnitScale,
  precision: string,
): Promise<TemplateBankCache | null> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDb();
    const key = makeCacheKey(modelHash, unitScale, precision);
    return await new Promise<TemplateBankCache | null>((resolve, reject) => {
      const tx = db!.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(key);
      req.onsuccess = () => {
        const res = req.result as TemplateBankCache | undefined;
        resolve(res ?? null);
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  } finally {
    db?.close();
  }
}

export async function putCachedTemplateBank(
  modelHash: string,
  unitScale: UnitScale,
  precision: string,
  views: TemplateViewEntry[],
): Promise<void> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDb();
    const entry: TemplateBankCache = {
      key: makeCacheKey(modelHash, unitScale, precision),
      modelHash,
      unitScale,
      createdAt: Date.now(),
      views,
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db!.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.put(entry);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error ?? new Error('Transaction aborted'));
    });
  } catch {
    // Cache writes are best-effort
  } finally {
    db?.close();
  }
}

export async function getCachedWeights(cacheId: string): Promise<WeightCacheEntry | null> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDb();
    const key = makeWeightCacheKey(cacheId);
    return await new Promise<WeightCacheEntry | null>((resolve, reject) => {
      const tx = db!.transaction(WEIGHTS_STORE_NAME, 'readonly');
      const store = tx.objectStore(WEIGHTS_STORE_NAME);
      const req = store.get(key);
      req.onsuccess = () => {
        const res = req.result as WeightCacheEntry | undefined;
        if (
          res &&
          res.version === WEIGHT_CACHE_VERSION &&
          res.bytes instanceof ArrayBuffer &&
          res.bytes.byteLength === res.byteLength
        ) {
          resolve(res);
        } else {
          resolve(null);
        }
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  } finally {
    db?.close();
  }
}

export async function putCachedWeights(
  cacheId: string,
  data: Omit<WeightCacheEntry, 'key' | 'version' | 'savedAt'>,
): Promise<boolean> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDb();
    const entry: WeightCacheEntry = {
      key: makeWeightCacheKey(cacheId),
      version: WEIGHT_CACHE_VERSION,
      savedAt: Date.now(),
      ...data,
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db!.transaction(WEIGHTS_STORE_NAME, 'readwrite');
      const store = tx.objectStore(WEIGHTS_STORE_NAME);
      store.put(entry);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error ?? new Error('Transaction aborted'));
    });
    return true;
  } catch {
    // Quota exceeded or private browsing — best effort
    return false;
  } finally {
    db?.close();
  }
}

export async function clearCachedWeights(cacheId?: string): Promise<void> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db!.transaction(WEIGHTS_STORE_NAME, 'readwrite');
      const store = tx.objectStore(WEIGHTS_STORE_NAME);
      if (cacheId) {
        store.delete(makeWeightCacheKey(cacheId));
      } else {
        store.clear();
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error ?? new Error('Transaction aborted'));
    });
  } catch {
    // Ignore cache clear failures
  } finally {
    db?.close();
  }
}
