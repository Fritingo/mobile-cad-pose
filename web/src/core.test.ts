import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeSimulatedPose,
  parseLayoutPreference,
  resolveAssetUrl,
  resolveLayoutMode,
} from './layoutMode';
import {
  cvToGlRotation3,
  cvToGlTranslation3,
  extractEulerDegrees,
  makePinholeProjectionMatrix,
  poseToMatrix4,
} from './coords';
import {
  deserializeTemplateBankBinary,
  float16ToFloat32,
  float32ToFloat16,
  serializeTemplateBankBinary,
} from './templateBank';
import type { TemplateViewEntry } from './types';
import {
  formatBytesMb,
  formatEngineLabel,
  formatEngineShortName,
  isCacheMetadataFresh,
  isValidSafetensorsHeader,
  resolveWorkerAssetUrl,
} from './weightUtils';

test('resolveLayoutMode handles explicit desktop/mobile and responsive auto breakpoints', () => {
  assert.equal(resolveLayoutMode('desktop', 390, 844), 'desktop');
  assert.equal(resolveLayoutMode('mobile', 1440, 900), 'mobile');
  assert.equal(resolveLayoutMode('auto', 1440, 900), 'desktop');
  assert.equal(resolveLayoutMode('auto', 390, 844), 'mobile');
  assert.equal(resolveLayoutMode('auto', 820, 1180), 'mobile');
  assert.equal(resolveLayoutMode('auto', 900, 1200), 'mobile');
  assert.equal(resolveLayoutMode('auto', 1024, 768), 'desktop');
});

test('parseLayoutPreference validates allowed values only', () => {
  assert.equal(parseLayoutPreference('auto'), 'auto');
  assert.equal(parseLayoutPreference('desktop'), 'desktop');
  assert.equal(parseLayoutPreference('mobile'), 'mobile');
  assert.equal(parseLayoutPreference('tablet'), null);
  assert.equal(parseLayoutPreference(null), null);
});

test('resolveAssetUrl works for root and GitHub Pages relative bases', () => {
  assert.equal(resolveAssetUrl('/demos/video.mp4', './'), './demos/video.mp4');
  assert.equal(resolveAssetUrl('demos/video.mp4', '/'), '/demos/video.mp4');
  assert.equal(resolveAssetUrl('/models/w.safetensors', '/mobile-cad-pose/'), '/mobile-cad-pose/models/w.safetensors');
});

test('computeSimulatedPose produces valid SO(3) rotation with det = +1 and projected 2D points', () => {
  const pose = computeSimulatedPose(1.5, 640, 480, 512, 512, 320, 240);
  const r = pose.rGl;
  // Determinant of 3x3 rotation matrix must be +1
  const det =
    r[0] * (r[4] * r[8] - r[5] * r[7]) -
    r[1] * (r[3] * r[8] - r[5] * r[6]) +
    r[2] * (r[3] * r[7] - r[4] * r[6]);
  assert.ok(Math.abs(det - 1) < 1e-6, `Expected det=1, got ${det}`);
  assert.ok(pose.inliers >= 12, `Expected >= 12 visible projected anchors, got ${pose.inliers}`);
  assert.equal(pose.points2d.length, pose.inliers * 2);
});

test('extractEulerDegrees zeroes relative rotation when reference equals current', () => {
  const pose = computeSimulatedPose(2.3, 640, 480, 512, 512, 320, 240);
  const absEuler = extractEulerDegrees(pose.rGl);
  assert.ok(Math.abs(absEuler.yawDeg) > 1 || Math.abs(absEuler.pitchDeg) > 1);

  const relEuler = extractEulerDegrees(pose.rGl, pose.rGl);
  assert.ok(Math.abs(relEuler.pitchDeg) < 1e-4);
  assert.ok(Math.abs(relEuler.yawDeg) < 1e-4);
  assert.ok(Math.abs(relEuler.rollDeg) < 1e-4);
});

test('coords helpers convert OpenCV to OpenGL and build finite matrices', () => {
  const tGl = cvToGlTranslation3([0.1, 0.2, 0.5]);
  assert.deepEqual(tGl, [0.1, -0.2, -0.5]);

  const rGl = cvToGlRotation3([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  assert.deepEqual(rGl, [1, -0, -0, -0, 1, 0, -0, 0, 1]);

  const m = poseToMatrix4([1, 0, 0, 0, 1, 0, 0, 0, 1], tGl);
  assert.equal(m.elements[12], 0.1);
  assert.equal(m.elements[13], -0.2);
  assert.equal(m.elements[14], -0.5);

  const proj = makePinholeProjectionMatrix(512, 512, 320, 240, 640, 480);
  assert.ok(proj.elements.every((v) => Number.isFinite(v)));
});

test('LBT1 binary serialization and Float16 LUT round-trip preserves tokens and 3D points', () => {
  const sampleVals = [0, 1, -1, 0.25, -0.125, 0.05078125, 0.75];
  for (const v of sampleVals) {
    const roundTrip = float16ToFloat32(float32ToFloat16(v));
    assert.ok(Math.abs(roundTrip - v) < 1e-3, `Float16 mismatch for ${v}: got ${roundTrip}`);
  }

  const numValid = 2;
  const tokens = new Float32Array(numValid * 384);
  for (let i = 0; i < tokens.length; i++) {
    tokens[i] = Math.sin(i * 0.03) * 0.1;
  }
  const points3d = new Float32Array([0.05, -0.02, 0.01, -0.04, 0.03, -0.02]);
  const input: TemplateViewEntry[] = [{ tokens, points3d, numValid }];

  const bin = serializeTemplateBankBinary(input);
  const decoded = deserializeTemplateBankBinary(bin);
  assert.equal(decoded.length, 1);
  assert.equal(decoded[0].numValid, numValid);
  for (let i = 0; i < points3d.length; i++) {
    assert.ok(Math.abs(decoded[0].points3d[i] - points3d[i]) < 1e-6);
  }
  for (let i = 0; i < tokens.length; i++) {
    assert.ok(Math.abs(decoded[0].tokens[i] - tokens[i]) < 2e-3);
  }
});

test('resolveWorkerAssetUrl avoids /assets/models/ 404 in bundled workers on GitHub Pages', () => {
  const appBase = 'https://fritingo.github.io/mobile-cad-pose/';
  const workerHref = 'https://fritingo.github.io/mobile-cad-pose/assets/worker-abc123.js';

  assert.equal(
    resolveWorkerAssetUrl('./models/lingbot_vits_f16.safetensors', appBase, workerHref),
    'https://fritingo.github.io/mobile-cad-pose/models/lingbot_vits_f16.safetensors',
  );
  assert.equal(
    resolveWorkerAssetUrl('./assets/web_engine_bg-xyz.wasm', appBase, workerHref),
    'https://fritingo.github.io/mobile-cad-pose/assets/web_engine_bg-xyz.wasm',
  );
  assert.equal(
    resolveWorkerAssetUrl('web_engine_bg-xyz.wasm', appBase, workerHref),
    'https://fritingo.github.io/mobile-cad-pose/assets/web_engine_bg-xyz.wasm',
  );
  assert.equal(
    resolveWorkerAssetUrl('https://cdn.example.com/model.safetensors', appBase, workerHref),
    'https://cdn.example.com/model.safetensors',
  );
  assert.equal(
    resolveWorkerAssetUrl('/src/wasm/web_engine_bg.wasm', 'http://localhost:3000/', 'http://localhost:3000/src/worker.ts'),
    'http://localhost:3000/src/wasm/web_engine_bg.wasm',
  );
});

test('isValidSafetensorsHeader accepts valid headers and rejects HTML/corrupt payloads', () => {
  const html = new TextEncoder().encode('<!doctype html><html>404 Not Found</html>');
  assert.equal(isValidSafetensorsHeader(html, 16), false);

  const validHeader = new TextEncoder().encode('{"__metadata__":{"format":"pt"}}');
  const buf = new Uint8Array(8 + validHeader.byteLength + 64);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, validHeader.byteLength, true);
  dv.setUint32(4, 0, true);
  buf.set(validHeader, 8);
  assert.equal(isValidSafetensorsHeader(buf, 32), true);
  assert.equal(isValidSafetensorsHeader(buf, 1_000_000), false);
});

test('isCacheMetadataFresh handles matching, stale, and offline HEAD metadata', () => {
  const cached = { etag: '"abc"', lastModified: 'Mon, 01 Jan 2026 00:00:00 GMT', byteLength: 43363544 };
  assert.equal(isCacheMetadataFresh(cached, null), true);
  assert.equal(isCacheMetadataFresh(cached, { etag: '"abc"', contentLength: 43363544 }), true);
  assert.equal(isCacheMetadataFresh(cached, { etag: '"def"', contentLength: 43363544 }), false);
  assert.equal(isCacheMetadataFresh(cached, { etag: '"abc"', contentLength: 12345 }), false);
});

test('engine label and byte formatting helpers produce clean HUD text', () => {
  assert.equal(formatBytesMb(43_363_544), '41.4 MB');
  assert.equal(formatEngineShortName('webgpu-f16'), 'WebGPU f16');
  assert.equal(formatEngineShortName('webgpu-f32'), 'WebGPU f32');
  assert.equal(formatEngineShortName('wasm-simd-f32'), 'WASM SIMD');
  assert.equal(formatEngineShortName('mock'), 'Sim Preview');
  assert.equal(formatEngineLabel('webgpu-f16', 42), 'WebGPU f16 · 42v');
  assert.equal(formatEngineLabel('--', 0, true), 'Loading...');
});
