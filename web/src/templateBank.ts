import * as THREE from 'three';
import { getCachedTemplateBank, putCachedTemplateBank } from './indexedDbCache';
import type { TemplateViewEntry, UnitScale } from './types';
import type { PoseWorkerClient } from './workerClient';

const TEMPLATE_SIZE = 224;
const PATCH_GRID = 14;
const PATCH_SIZE = 16; // 14 * 16 = 224
const EMBED_DIM = 384;
const MAX_LINEAR_DEPTH = 10.0;
const LBT1_MAGIC = [0x4c, 0x42, 0x54, 0x31]; // "LBT1"

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

let f16ToF32Lut: Float32Array | null = null;

function getFloat16Lut(): Float32Array {
  if (f16ToF32Lut) return f16ToF32Lut;
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      lut[h] = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    } else if (e === 0x1f) {
      lut[h] = f ? NaN : (s ? -1 : 1) * Infinity;
    } else {
      lut[h] = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
    }
  }
  f16ToF32Lut = lut;
  return lut;
}

export function float32ToFloat16(val: number): number {
  f32View[0] = val;
  const x = u32View[0];
  let bits = (x >> 16) & 0x8000;
  let m = (x >> 12) & 0x07ff;
  const e = (x >> 23) & 0xff;
  if (e < 103) return bits;
  if (e > 142) {
    bits |= 0x7c00;
    bits |= (e === 255 ? 0 : 1) && (x & 0x007fffff);
    return bits;
  }
  if (e < 113) {
    m |= 0x0800;
    bits |= (m >> (114 - e)) + ((m >> (113 - e)) & 1);
    return bits;
  }
  bits |= ((e - 112) << 10) | (m >> 1);
  bits += m & 1;
  return bits;
}

export function float16ToFloat32(h: number): number {
  return getFloat16Lut()[h & 0xffff];
}

/**
 * Serialize template bank views to compact "LBT1" binary format:
 * - 4B magic "LBT1"
 * - u32 little-endian viewCount
 * - per view: u32 numValid, f32[numValid*3] points3d, u16/f16[numValid*384] tokens
 */
export function serializeTemplateBankBinary(views: TemplateViewEntry[]): ArrayBuffer {
  let totalBytes = 8; // magic + viewCount
  for (const v of views) {
    totalBytes += 4 + v.numValid * 3 * 4 + v.numValid * EMBED_DIM * 2;
  }
  const buf = new ArrayBuffer(totalBytes);
  const bytes = new Uint8Array(buf);
  const dv = new DataView(buf);
  bytes[0] = LBT1_MAGIC[0];
  bytes[1] = LBT1_MAGIC[1];
  bytes[2] = LBT1_MAGIC[2];
  bytes[3] = LBT1_MAGIC[3];
  dv.setUint32(4, views.length, true);

  let offset = 8;
  for (const v of views) {
    dv.setUint32(offset, v.numValid, true);
    offset += 4;
    const ptsCount = v.numValid * 3;
    for (let i = 0; i < ptsCount; i++) {
      dv.setFloat32(offset, v.points3d[i], true);
      offset += 4;
    }
    const tokCount = v.numValid * EMBED_DIM;
    for (let i = 0; i < tokCount; i++) {
      dv.setUint16(offset, float32ToFloat16(v.tokens[i]), true);
      offset += 2;
    }
  }
  return buf;
}

/**
 * Deserialize compact "LBT1" binary template bank into TemplateViewEntry[].
 * Uses a precomputed 64K Float16->Float32 lookup table for fast mobile loading.
 */
export function deserializeTemplateBankBinary(buf: ArrayBuffer): TemplateViewEntry[] {
  const bytes = new Uint8Array(buf);
  if (
    bytes.byteLength < 8 ||
    bytes[0] !== LBT1_MAGIC[0] ||
    bytes[1] !== LBT1_MAGIC[1] ||
    bytes[2] !== LBT1_MAGIC[2] ||
    bytes[3] !== LBT1_MAGIC[3]
  ) {
    throw new Error('Invalid LBT1 template bank header');
  }
  const dv = new DataView(buf);
  const lut = getFloat16Lut();
  const viewCount = dv.getUint32(4, true);
  const views: TemplateViewEntry[] = new Array(viewCount);
  let offset = 8;

  for (let vi = 0; vi < viewCount; vi++) {
    if (offset + 4 > bytes.byteLength) {
      throw new Error(`Truncated LBT1 template bank at view ${vi}`);
    }
    const numValid = dv.getUint32(offset, true);
    offset += 4;
    const ptsCount = numValid * 3;
    const tokCount = numValid * EMBED_DIM;
    const neededBytes = ptsCount * 4 + tokCount * 2;
    if (offset + neededBytes > bytes.byteLength) {
      throw new Error(`Truncated LBT1 view payload at view ${vi}`);
    }

    const points3d = new Float32Array(ptsCount);
    for (let i = 0; i < ptsCount; i++) {
      points3d[i] = dv.getFloat32(offset, true);
      offset += 4;
    }
    const tokens = new Float32Array(tokCount);
    for (let i = 0; i < tokCount; i++) {
      tokens[i] = lut[dv.getUint16(offset, true)];
      offset += 2;
    }
    views[vi] = { tokens, points3d, numValid };
  }
  return views;
}

/**
 * Generates 42 unique unit-sphere directions from an icosahedron subdivided once (level 1).
 */
export function generateIcosphereViewpoints(): THREE.Vector3[] {
  const geom = new THREE.IcosahedronGeometry(1, 1);
  const pos = geom.getAttribute('position');
  const seen = new Set<string>();
  const dirs: THREE.Vector3[] = [];
  const tmp = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    tmp.fromBufferAttribute(pos, i).normalize();
    const key = `${Math.round(tmp.x * 1000)},${Math.round(tmp.y * 1000)},${Math.round(tmp.z * 1000)}`;
    if (!seen.has(key)) {
      seen.add(key);
      dirs.push(tmp.clone());
    }
  }
  geom.dispose();
  return dirs;
}

/**
 * Custom linear-depth shader material encoding positive camera-space depth Z
 * into RGB channels (reliable across iOS Safari, Chrome, and desktop WebGL2).
 */
function createLinearDepthMaterial(maxDepth: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uMaxDepth: { value: maxDepth },
    },
    vertexShader: /* glsl */ `
      varying float vViewDepth;
      void main() {
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        vViewDepth = -mvPosition.z;
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uMaxDepth;
      varying float vViewDepth;
      void main() {
        float d = clamp(vViewDepth / uMaxDepth, 0.0, 1.0);
        float hi = floor(d * 255.0) / 255.0;
        float lo = fract(d * 255.0);
        gl_FragColor = vec4(hi, lo, 0.0, 1.0);
      }
    `,
    side: THREE.DoubleSide,
  });
}

function decodeLinearDepth(r: number, g: number, a: number, maxDepth: number): number {
  if (a < 128) return 0;
  const hi = r / 255.0;
  const lo = g / 255.0;
  const d = hi + lo / 255.0;
  if (d <= 0.0001) return 0;
  return d * maxDepth;
}

/**
 * Build or load a 42-view template bank for the given centered CAD Object3D.
 * Uses Three.js WebGL2 RGB + linear-depth render targets, extracts L2-normalized
 * patch tokens via the worker, back-projects foreground patches to 3D CAD surface
 * points, uploads to the worker engine, and caches in IndexedDB.
 */
export async function buildTemplateBank(
  cadRoot: THREE.Object3D,
  modelHash: string,
  unitScale: UnitScale,
  worker: PoseWorkerClient,
  onProgress?: (done: number, total: number) => void,
  usingMock = false,
  precision = 'f16',
  prebuiltTemplateUrl?: string,
): Promise<{ views: TemplateViewEntry[]; fromCache: boolean; source: 'indexeddb' | 'prebuilt' | 'live' }> {
  if (!usingMock) {
    const cached = await getCachedTemplateBank(modelHash, unitScale, precision);
    if (cached && cached.views.length > 0) {
      await worker.call('clear_templates', {});
      for (let i = 0; i < cached.views.length; i++) {
        const v = cached.views[i];
        await worker.call('add_template_view', {
          tokens: v.tokens,
          points3d: v.points3d,
          numValid: v.numValid,
        });
        onProgress?.(i + 1, cached.views.length);
      }
      return { views: cached.views, fromCache: true, source: 'indexeddb' };
    }
  }

  if (prebuiltTemplateUrl) {
    try {
      const resp = await fetch(prebuiltTemplateUrl);
      if (resp.ok) {
        const buf = await resp.arrayBuffer();
        const views = deserializeTemplateBankBinary(buf);
        if (views.length > 0) {
          await worker.call('clear_templates', {});
          for (let i = 0; i < views.length; i++) {
            const v = views[i];
            await worker.call('add_template_view', {
              tokens: v.tokens,
              points3d: v.points3d,
              numValid: v.numValid,
            });
            onProgress?.(i + 1, views.length);
          }
          return { views, fromCache: true, source: 'prebuilt' };
        }
      }
    } catch (err) {
      console.warn('[templateBank] Prebuilt template fetch failed, falling back to live build:', err);
    }
  }

  const bbox = new THREE.Box3().setFromObject(cadRoot);
  const sphere = new THREE.Sphere();
  bbox.getBoundingSphere(sphere);
  const radius = Math.max(sphere.radius, 0.01);

  const fovDeg = 45;
  const fovRad = THREE.MathUtils.degToRad(fovDeg);
  const camDist = (radius / Math.sin(fovRad / 2)) * 0.85;
  const fx = TEMPLATE_SIZE / (2 * Math.tan(fovRad / 2));
  const fy = fx;
  const cx = TEMPLATE_SIZE / 2;
  const cy = TEMPLATE_SIZE / 2;

  const scene = new THREE.Scene();
  scene.background = null;
  const ambient = new THREE.AmbientLight(0xffffff, 0.65);
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
  keyLight.position.set(1.5, 2.0, 2.0);
  const rimLight = new THREE.DirectionalLight(0xdbeafe, 0.75);
  rimLight.position.set(-1.5, 1.0, -2.0);
  scene.add(ambient, keyLight, rimLight);

  const clone = cadRoot.clone(true);
  clone.position.sub(sphere.center);
  scene.add(clone);

  const camera = new THREE.PerspectiveCamera(fovDeg, 1, 0.01, MAX_LINEAR_DEPTH);

  const offscreen = document.createElement('canvas');
  offscreen.width = TEMPLATE_SIZE;
  offscreen.height = TEMPLATE_SIZE;
  const renderer = new THREE.WebGLRenderer({
    canvas: offscreen,
    alpha: true,
    antialias: true,
    preserveDrawingBuffer: true,
  });
  renderer.setSize(TEMPLATE_SIZE, TEMPLATE_SIZE, false);
  renderer.setPixelRatio(1);

  const rgbTarget = new THREE.WebGLRenderTarget(TEMPLATE_SIZE, TEMPLATE_SIZE, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
  });
  const depthTarget = new THREE.WebGLRenderTarget(TEMPLATE_SIZE, TEMPLATE_SIZE, {
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RGBAFormat,
  });
  const depthMat = createLinearDepthMaterial(MAX_LINEAR_DEPTH);

  const rgbPixels = new Uint8Array(TEMPLATE_SIZE * TEMPLATE_SIZE * 4);
  const depthPixels = new Uint8Array(TEMPLATE_SIZE * TEMPLATE_SIZE * 4);

  const directions = generateIcosphereViewpoints();
  const views: TemplateViewEntry[] = [];
  const BATCH_SIZE = 6;
  const singleViewBytes = TEMPLATE_SIZE * TEMPLATE_SIZE * 4;
  const singleViewTokens = PATCH_GRID * PATCH_GRID * EMBED_DIM;

  await worker.call('clear_templates', {});

  try {
    for (let batchStart = 0; batchStart < directions.length; batchStart += BATCH_SIZE) {
      const batchEnd = Math.min(batchStart + BATCH_SIZE, directions.length);
      const batchCount = batchEnd - batchStart;
      const batchRgba = new Uint8Array(batchCount * singleViewBytes);
      const batchDepths: Uint8Array[] = [];
      const batchInvCams: THREE.Matrix4[] = [];

      for (let j = 0; j < batchCount; j++) {
        const dir = directions[batchStart + j];
        camera.position.copy(dir).multiplyScalar(camDist);
        camera.up.set(0, Math.abs(dir.y) > 0.95 ? 0 : 1, Math.abs(dir.y) > 0.95 ? 1 : 0);
        camera.lookAt(0, 0, 0);
        camera.updateMatrixWorld(true);

        // 1. Render RGB on neutral studio gray
        scene.overrideMaterial = null;
        renderer.setRenderTarget(rgbTarget);
        renderer.setClearColor(0x6b7280, 1.0);
        renderer.clear();
        renderer.render(scene, camera);
        renderer.readRenderTargetPixels(rgbTarget, 0, 0, TEMPLATE_SIZE, TEMPLATE_SIZE, rgbPixels);

        // 2. Render linear depth (positive OpenCV Z)
        scene.overrideMaterial = depthMat;
        renderer.setRenderTarget(depthTarget);
        renderer.setClearColor(0x000000, 0);
        renderer.clear();
        renderer.render(scene, camera);
        renderer.readRenderTargetPixels(depthTarget, 0, 0, TEMPLATE_SIZE, TEMPLATE_SIZE, depthPixels);
        renderer.setRenderTarget(null);

        // Flip Y for top-left image origin expected by ViT
        const dstOffset = j * singleViewBytes;
        for (let y = 0; y < TEMPLATE_SIZE; y++) {
          const srcRow = (TEMPLATE_SIZE - 1 - y) * TEMPLATE_SIZE * 4;
          const dstRow = dstOffset + y * TEMPLATE_SIZE * 4;
          batchRgba.set(rgbPixels.subarray(srcRow, srcRow + TEMPLATE_SIZE * 4), dstRow);
        }

        batchDepths.push(new Uint8Array(depthPixels));
        batchInvCams.push(new THREE.Matrix4().copy(camera.matrixWorld));
      }

      const { tokens: batchTokens } = await worker.call(
        'extract_template_patches_batch',
        { batchRgba, batchSize: batchCount },
        [batchRgba.buffer],
      );

      for (let j = 0; j < batchCount; j++) {
        const tokens = batchTokens.subarray(j * singleViewTokens, (j + 1) * singleViewTokens);
        const dp = batchDepths[j];
        const invCam = batchInvCams[j];

        // 3. Back-project valid foreground patches into 3D CAD surface points
        const validTokens: number[] = [];
        const validPoints: number[] = [];
        const pCam = new THREE.Vector3();

        for (let py = 0; py < PATCH_GRID; py++) {
          for (let px = 0; px < PATCH_GRID; px++) {
            const u = px * PATCH_SIZE + PATCH_SIZE * 0.5;
            const v = py * PATCH_SIZE + PATCH_SIZE * 0.5;
            const sampleX = Math.floor(u);
            const sampleY = TEMPLATE_SIZE - 1 - Math.floor(v);
            const idx = (sampleY * TEMPLATE_SIZE + sampleX) * 4;

            const zCv = decodeLinearDepth(dp[idx], dp[idx + 1], dp[idx + 3], MAX_LINEAR_DEPTH);
            if (zCv <= 0.001) continue;

            // OpenCV back-projection -> Three.js camera space (S = diag(1,-1,-1)) -> CAD object space
            const xCv = ((u - cx) / fx) * zCv;
            const yCv = ((v - cy) / fy) * zCv;
            pCam.set(xCv, -yCv, -zCv).applyMatrix4(invCam);

            validPoints.push(pCam.x, pCam.y, pCam.z);
            const patchIdx = py * PATCH_GRID + px;
            const base = patchIdx * EMBED_DIM;
            for (let d = 0; d < EMBED_DIM; d++) {
              validTokens.push(tokens[base + d]);
            }
          }
        }

        const numValid = validPoints.length / 3;
        if (numValid > 0) {
          const entry: TemplateViewEntry = {
            tokens: new Float32Array(validTokens),
            points3d: new Float32Array(validPoints),
            numValid,
          };
          views.push(entry);
          await worker.call('add_template_view', {
            tokens: entry.tokens,
            points3d: entry.points3d,
            numValid: entry.numValid,
          });
        }
      }

      onProgress?.(batchEnd, directions.length);
    }
  } finally {
    rgbTarget.dispose();
    depthTarget.dispose();
    depthMat.dispose();
    renderer.dispose();
  }

  if (!usingMock) {
    await putCachedTemplateBank(modelHash, unitScale, precision, views);
  }
  return { views, fromCache: false, source: 'live' };
}
