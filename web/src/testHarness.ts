import * as THREE from 'three';
import { sha256Hex } from './indexedDbCache';
import { buildTemplateBank } from './templateBank';
import type { PoseHud } from './hud';
import type { ArOverlayRenderer } from './renderer';
import type { AutotestResult } from './types';
import type { PoseWorkerClient } from './workerClient';

interface PerformanceWithMemory extends Performance {
  memory?: { usedJSHeapSize: number };
}

function getUsedMemoryBytes(): number | null {
  const perf = performance as PerformanceWithMemory;
  return typeof perf.memory?.usedJSHeapSize === 'number'
    ? perf.memory.usedJSHeapSize
    : null;
}

/**
 * Builds a procedural CAD-like L-bracket mesh for webcam-free synthetic autotesting.
 */
export function createProceduralCadMesh(): THREE.Group {
  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({
    color: 0x3b82f6,
    metalness: 0.4,
    roughness: 0.35,
  });

  const base = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.03, 0.12), mat);
  base.position.set(0, -0.04, 0);
  const riser = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.12, 0.12), mat);
  riser.position.set(-0.065, 0.02, 0);
  const boss = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.05, 24), mat);
  boss.position.set(0.03, -0.01, 0);

  group.add(base, riser, boss);
  return group;
}

function renderSyntheticFrame(
  width: number,
  height: number,
  cad: THREE.Object3D,
): Uint8Array {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const renderer = new THREE.WebGLRenderer({ canvas, preserveDrawingBuffer: true });
  renderer.setSize(width, height, false);
  renderer.setClearColor(0x1e293b, 1);

  const scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 1.0));
  const dir = new THREE.DirectionalLight(0xffffff, 1.2);
  dir.position.set(1, 2, 2);
  scene.add(dir);

  const clone = cad.clone(true);
  clone.rotation.set(0.25, 0.6, 0);
  scene.add(clone);

  const cam = new THREE.PerspectiveCamera(45, width / height, 0.01, 20);
  cam.position.set(0, 0, 0.5);
  cam.lookAt(0, 0, 0);

  renderer.render(scene, cam);
  const gl = renderer.getContext();
  const pixels = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  renderer.dispose();
  return pixels;
}

/**
 * Runs `?autotest=1` synthetic verification:
 * - Procedural 3D CAD mesh (no webcam required)
 * - 42-view template bank generation
 * - Live tracking frames
 * - 50 consecutive ViT relocalization cycles
 * - Reports console-error count, per-cycle latency, and memory delta to
 *   window.__AUTOTEST_RESULT__ and HUD.
 */
export async function runAutotest(
  worker: PoseWorkerClient,
  renderer: ArOverlayRenderer,
  hud: PoseHud,
  precision: string,
  usingMock: boolean,
): Promise<AutotestResult> {
  let consoleErrors = 0;
  const origError = console.error;
  console.error = (...args: unknown[]) => {
    consoleErrors += 1;
    origError.apply(console, args);
  };

  const memBefore = getUsedMemoryBytes();
  const relocLatenciesMs: number[] = [];
  let trackCycles = 0;
  let totalTrackMs = 0;
  let templateCount = 0;
  let templateBuildMs = 0;
  let errorMsg: string | undefined;

  try {
    hud.setStatus('Autotest: building procedural CAD...');
    const cad = createProceduralCadMesh();
    renderer.setCadObject(cad);

    const bbox = new THREE.Box3().setFromObject(cad);
    const size = new THREE.Vector3();
    bbox.getSize(size);
    hud.setBbox(size.x, size.y, size.z);

    const hashBytes = new TextEncoder().encode('autotest-procedural-l-bracket-v1');
    const modelHash = await sha256Hex(hashBytes.buffer);

    const t0 = performance.now();
    const { views } = await buildTemplateBank(
      cad,
      modelHash,
      'm',
      worker,
      (done, total) => {
        hud.setStatus(`Autotest: templates ${done}/${total}`);
      },
      usingMock,
      precision,
    );
    templateBuildMs = performance.now() - t0;
    templateCount = views.length;

    const width = 320;
    const height = 240;
    const fx = 0.8 * Math.max(width, height);
    const fy = fx;
    const cx = width / 2;
    const cy = height / 2;
    const rgba = renderSyntheticFrame(width, height, cad);

    renderer.setIntrinsics({ fx, fy, cx, cy, width, height });

    hud.setStatus('Autotest: running 10 tracking frames...');
    for (let i = 0; i < 10; i++) {
      const trk = await worker.call('track_frame_from_buffer', {
        rgba,
        width,
        height,
        dtSec: 1 / 30,
        fx,
        fy,
        cx,
        cy,
      });
      trackCycles += 1;
      totalTrackMs += trk.track_ms;
      renderer.updatePose(trk.r_gl, trk.t_gl, trk.state === 'TRACKING');
      renderer.render();
    }

    hud.setStatus('Autotest: running 50 ViT relocalization cycles...');
    const relocCycles = 50;
    const roiSize = 224;
    const roiX = Math.max(0, Math.floor((width - roiSize) / 2));
    const roiY = Math.max(0, Math.floor((height - roiSize) / 2));

    for (let i = 0; i < relocCycles; i++) {
      const start = performance.now();
      const rel = await worker.call('relocalize_from_buffer', {
        rgba,
        width,
        height,
        roiX,
        roiY,
        roiSize,
        fx,
        fy,
        cx,
        cy,
      });
      const elapsed = performance.now() - start;
      relocLatenciesMs.push(elapsed);

      hud.updateMetrics({
        state: rel.state,
        vitMs: rel.vit_ms || elapsed,
        trackMs: trackCycles > 0 ? totalTrackMs / trackCycles : 0,
        inliers: rel.inliers,
        inlierRatio: rel.total_matches > 0 ? rel.inliers / rel.total_matches : 0,
        precision,
        templateCount,
      });
      if ((i + 1) % 10 === 0) {
        hud.setStatus(`Autotest: reloc ${i + 1}/${relocCycles}`);
      }
    }
  } catch (err) {
    errorMsg = err instanceof Error ? err.message : String(err);
  } finally {
    console.error = origError;
  }

  const memAfter = getUsedMemoryBytes();
  const sorted = [...relocLatenciesMs].sort((a, b) => a - b);
  const avgRelocMs =
    sorted.length > 0 ? sorted.reduce((a, b) => a + b, 0) / sorted.length : 0;
  const p95RelocMs =
    sorted.length > 0 ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] : 0;

  const result: AutotestResult = {
    passed: !errorMsg && consoleErrors === 0 && relocLatenciesMs.length === 50,
    consoleErrors,
    templateCount,
    templateBuildMs,
    relocCycles: relocLatenciesMs.length,
    relocLatenciesMs,
    avgRelocMs,
    p95RelocMs,
    trackCycles,
    avgTrackMs: trackCycles > 0 ? totalTrackMs / trackCycles : 0,
    memoryBeforeBytes: memBefore,
    memoryAfterBytes: memAfter,
    memoryDeltaBytes:
      memBefore !== null && memAfter !== null ? memAfter - memBefore : null,
    precision,
    usingMock,
    error: errorMsg,
  };

  window.__AUTOTEST_RESULT__ = result;
  hud.showAutotestResult(result);
  hud.setStatus(result.passed ? 'Autotest PASS' : 'Autotest FAIL');
  return result;
}
