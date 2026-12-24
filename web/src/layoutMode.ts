export type LayoutPreference = 'auto' | 'desktop' | 'mobile';
export type EffectiveLayoutMode = 'desktop' | 'mobile';

export const MOBILE_BREAKPOINT_PX = 820;

/**
 * Resolve the effective layout mode given user preference and viewport dimensions.
 */
export function resolveLayoutMode(
  preference: LayoutPreference,
  viewportWidth: number,
  viewportHeight: number,
): EffectiveLayoutMode {
  if (preference === 'desktop' || preference === 'mobile') {
    return preference;
  }
  if (viewportWidth <= MOBILE_BREAKPOINT_PX) {
    return 'mobile';
  }
  // Portrait narrow tablets/phones also default to mobile layout
  if (viewportHeight > viewportWidth && viewportWidth < 960) {
    return 'mobile';
  }
  return 'desktop';
}

/**
 * Parse a layout preference from URL query string (`?mode=mobile|desktop|auto`)
 * or saved storage value.
 */
export function parseLayoutPreference(raw: string | null | undefined): LayoutPreference | null {
  if (raw === 'desktop' || raw === 'mobile' || raw === 'auto') {
    return raw;
  }
  return null;
}

/**
 * Resolve a public asset path relative to a Vite BASE_URL so it works both at
 * domain root (`/`) and under GitHub Pages subpaths (`/<repo>/` or `./`).
 */
export function resolveAssetUrl(assetPath: string, baseUrl = './'): string {
  const cleanPath = assetPath.replace(/^\/+/, '');
  if (!baseUrl || baseUrl === '/') {
    return `/${cleanPath}`;
  }
  const normalizedBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  return `${normalizedBase}${cleanPath}`;
}

export interface SimulatedPose {
  rGl: number[];
  tGl: number[];
  rCv: number[];
  tCv: number[];
  points2d: number[];
  inliers: number;
  inlierRatio: number;
}

/**
 * Compute a smooth, physically valid right-handed 6-DoF pose and projected 2D
 * tracking points for browser preview mode when native WASM weights are absent.
 */
export function computeSimulatedPose(
  elapsedSec: number,
  width: number,
  height: number,
  fx: number,
  fy: number,
  cx: number,
  cy: number,
): SimulatedPose {
  // Smooth continuous handheld-style pitch/yaw/roll oscillation (radians)
  const pitch = 0.22 * Math.sin(elapsedSec * 0.85) + 0.08;
  const yaw = 0.42 * Math.sin(elapsedSec * 0.55);
  const roll = 0.16 * Math.cos(elapsedSec * 0.72);

  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cyaw = Math.cos(yaw);
  const syaw = Math.sin(yaw);
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);

  // R = Ry(yaw) * Rx(pitch) * Rz(roll) — proper SO(3) rotation matrix (det = +1)
  const r00 = cyaw * cr + syaw * sp * sr;
  const r01 = -cyaw * sr + syaw * sp * cr;
  const r02 = syaw * cp;
  const r10 = cp * sr;
  const r11 = cp * cr;
  const r12 = -sp;
  const r20 = -syaw * cr + cyaw * sp * sr;
  const r21 = syaw * sr + cyaw * sp * cr;
  const r22 = cyaw * cp;

  const rGl = [r00, r01, r02, r10, r11, r12, r20, r21, r22];
  const tx = 0.014 * Math.sin(elapsedSec * 0.6);
  const ty = 0.008 * Math.cos(elapsedSec * 0.9);
  const tz = -0.44 - 0.025 * Math.sin(elapsedSec * 0.45);
  const tGl = [tx, ty, tz];

  // Camera-only flip S = diag(1, -1, -1) back to OpenCV convention
  const rCv = [r00, r01, r02, -r10, -r11, -r12, -r20, -r21, -r22];
  const tCv = [tx, -ty, -tz];

  // Project 18 deterministic 3D object-space surface anchors into image pixels
  const anchors: readonly [number, number, number][] = [
    [-0.065, 0.025, 0.02],
    [0.065, 0.025, 0.02],
    [-0.055, -0.025, 0.02],
    [0.055, -0.025, 0.02],
    [0.0, 0.032, 0.028],
    [0.0, -0.02, 0.028],
    [-0.035, 0.008, 0.032],
    [0.035, 0.008, 0.032],
    [-0.072, -0.042, -0.01],
    [0.072, -0.042, -0.01],
    [-0.022, 0.024, 0.025],
    [0.022, 0.024, 0.025],
    [-0.045, -0.008, 0.024],
    [0.045, -0.008, 0.024],
    [0.0, 0.0, 0.034],
    [-0.058, 0.036, 0.008],
    [0.058, 0.036, 0.008],
    [0.0, -0.034, 0.015],
  ];

  const points2d: number[] = [];
  for (const [ox, oy, oz] of anchors) {
    const camX = rCv[0] * ox + rCv[1] * oy + rCv[2] * oz + tCv[0];
    const camY = rCv[3] * ox + rCv[4] * oy + rCv[5] * oz + tCv[1];
    const camZ = rCv[6] * ox + rCv[7] * oy + rCv[8] * oz + tCv[2];
    if (camZ > 0.05) {
      const u = (fx * camX) / camZ + cx;
      const v = (fy * camY) / camZ + cy;
      if (u >= 0 && u <= width && v >= 0 && v <= height) {
        points2d.push(u, v);
      }
    }
  }

  const inliers = points2d.length / 2;
  return {
    rGl,
    tGl,
    rCv,
    tCv,
    points2d,
    inliers,
    inlierRatio: inliers > 0 ? Math.min(1, inliers / anchors.length) : 0,
  };
}
