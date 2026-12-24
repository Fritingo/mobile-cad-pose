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
export const DEFAULT_WEIGHTS_F16_URL = resolveAssetUrl('models/lingbot_vits_f16.safetensors', BASE);
export const DEFAULT_WEIGHTS_F32_URL = resolveAssetUrl('models/lingbot_vits_f32.safetensors', BASE);
export const DEMO_YOUTUBE_URL = 'https://youtu.be/KAvwl27SnvA?si=22l3nj5083PJ1yIO';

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
