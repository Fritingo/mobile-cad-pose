import { resolveAssetUrl } from './layoutMode';
import type { UnitScale } from './types';

export interface TargetModelPreset {
  id: string;
  label: string;
  url: string;
  prebuiltTemplateUrl?: string;
  unitScale: UnitScale;
  targetLongestDimM: number;
}

const BASE = import.meta.env.BASE_URL ?? './';

export const DEMO_VIDEO_URL = resolveAssetUrl('demos/dualsense_demo.mp4', BASE);
export const DEFAULT_WEIGHTS_F16_PATH = 'models/lingbot_vits_f16.safetensors';
export const DEFAULT_WEIGHTS_F16_URL = resolveAssetUrl(DEFAULT_WEIGHTS_F16_PATH, BASE);
export const DEFAULT_WEIGHTS_F32_URL = resolveAssetUrl('models/lingbot_vits_f32.safetensors', BASE);
export const DEFAULT_WEIGHTS_CACHE_KEY = DEFAULT_WEIGHTS_F16_PATH;
export const ESTIMATED_WEIGHTS_F16_BYTES = 43_363_544;
export const DEMO_YOUTUBE_URL = 'https://youtu.be/KAvwl27SnvA?si=22l3nj5083PJ1yIO';
export const GITHUB_REPO_URL = 'https://github.com/fritingo/mobile-cad-pose';

/**
 * Resolve the application root base URL on the main thread so bundled Web Workers
 * (which execute from `assets/worker-<hash>.js`) never mis-resolve `./` paths.
 */
export function getAppBaseUrl(): string {
  if (typeof window === 'undefined' || !window.location?.href) {
    return BASE;
  }
  return new URL(BASE, window.location.href).toString();
}

/**
 * Resolve a public asset URL to an absolute URL on the main thread.
 */
export function resolveAbsoluteAssetUrl(assetUrl: string): string {
  if (typeof window === 'undefined' || !window.location?.href) {
    return assetUrl;
  }
  return new URL(assetUrl, window.location.href).toString();
}

/**
 * Ordered list of candidate weight URLs (primary local Pages/static host first,
 * followed by any optional fallback mirrors).
 */
export function getDefaultWeightUrls(extraFallbacks: readonly string[] = []): string[] {
  const urls: string[] = [resolveAbsoluteAssetUrl(DEFAULT_WEIGHTS_F16_URL)];
  for (const fallback of extraFallbacks) {
    if (fallback && !urls.includes(fallback)) {
      urls.push(fallback);
    }
  }
  return urls;
}

export const TARGET_MODEL_PRESETS: TargetModelPreset[] = [
  {
    id: 'dualsense',
    label: 'PS5 DualSense 搖桿',
    url: resolveAssetUrl('demos/models/playstation_5_dualsense.glb', BASE),
    prebuiltTemplateUrl: resolveAssetUrl('demos/templates/dualsense_v2.bin', BASE),
    unitScale: 'm',
    targetLongestDimM: 0.16,
  },
  {
    id: 'cola_can',
    label: '可樂罐 (Cola Can)',
    url: resolveAssetUrl('demos/models/cola_can.glb', BASE),
    prebuiltTemplateUrl: resolveAssetUrl('demos/templates/cola_can_v2.bin', BASE),
    unitScale: 'm',
    targetLongestDimM: 0.122,
  },
  {
    id: 'coca_cola_bottle',
    label: '可口可樂瓶 (Coca-Cola Bottle)',
    url: resolveAssetUrl('demos/models/coca-cola_bottle.glb', BASE),
    prebuiltTemplateUrl: resolveAssetUrl('demos/templates/coca_cola_bottle_v2.bin', BASE),
    unitScale: 'm',
    targetLongestDimM: 0.2,
  },
];
