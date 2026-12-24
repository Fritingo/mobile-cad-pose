import type { TemplateBankCache, TemplateViewEntry, UnitScale } from './types';

const DB_NAME = 'mobile-cad-pose-templates';
const DB_VERSION = 2;
const STORE_NAME = 'banks';
export const CACHE_FORMAT_VERSION = 'v2-gray-tight';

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
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
  });
}

export function makeCacheKey(modelHash: string, unitScale: UnitScale, precision: string): string {
  return `${CACHE_FORMAT_VERSION}::${modelHash}::${unitScale}::${precision}`;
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
  // Simple fallback hash for insecure contexts
  const bytes = new Uint8Array(buffer);
  let h = 2166136261;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

export async function getCachedTemplateBank(
  modelHash: string,
  unitScale: UnitScale,
  precision: string,
): Promise<TemplateBankCache | null> {
  try {
    const db = await openDb();
    const key = makeCacheKey(modelHash, unitScale, precision);
    return await new Promise<TemplateBankCache | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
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
  }
}

export async function putCachedTemplateBank(
  modelHash: string,
  unitScale: UnitScale,
  precision: string,
  views: TemplateViewEntry[],
): Promise<void> {
  try {
    const db = await openDb();
    const entry: TemplateBankCache = {
      key: makeCacheKey(modelHash, unitScale, precision),
      modelHash,
      unitScale,
      createdAt: Date.now(),
      views,
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.put(entry);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } catch {
    // Cache writes are best-effort
  }
}
