import type { UnitScale } from './types';

export interface TargetModelPreset {
  id: string;
  label: string;
  url: string;
  prebuiltTemplateUrl?: string;
  unitScale: UnitScale;
  targetLongestDimM: number;
}

export const DEMO_VIDEO_URL = '/demos/dualsense_demo.mp4';
export const DEMO_YOUTUBE_URL = 'https://youtu.be/KAvwl27SnvA?si=22l3nj5083PJ1yIO';

export const TARGET_MODEL_PRESETS: TargetModelPreset[] = [
  {
    id: 'dualsense',
    label: 'PS5 DualSense 搖桿',
    url: '/demos/models/playstation_5_dualsense.glb',
    prebuiltTemplateUrl: '/demos/templates/dualsense_v2.bin',
    unitScale: 'm',
    targetLongestDimM: 0.16,
  },
  {
    id: 'cola_can',
    label: '可樂罐 (Cola Can)',
    url: '/demos/models/cola_can.glb',
    prebuiltTemplateUrl: '/demos/templates/cola_can_v2.bin',
    unitScale: 'm',
    targetLongestDimM: 0.122,
  },
  {
    id: 'coca_cola_bottle',
    label: '可口可樂瓶 (Coca-Cola Bottle)',
    url: '/demos/models/coca-cola_bottle.glb',
    prebuiltTemplateUrl: '/demos/templates/coca_cola_bottle_v2.bin',
    unitScale: 'm',
    targetLongestDimM: 0.2,
  },
];
