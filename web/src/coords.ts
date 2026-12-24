import * as THREE from 'three';

/**
 * Coordinate conversion between:
 * - OpenCV / Vision convention: (+X right, +Y down, +Z forward)
 * - Three.js / OpenGL convention: (+X right, +Y up, -Z forward)
 *
 * Conversion matrix S = diag(1, -1, -1) (its own inverse).
 */

// Pre-allocated scratch math objects to eliminate per-frame GC churn in the render loop.
const _mCurr = new THREE.Matrix3();
const _mRefT = new THREE.Matrix3();
const _mRel = new THREE.Matrix3();
const _m4Euler = new THREE.Matrix4();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');

const RAD_TO_DEG = 180 / Math.PI;

export function cvToGlVec3(x: number, y: number, z: number): THREE.Vector3 {
  return new THREE.Vector3(x, -y, -z);
}

export function glToCvVec3(v: THREE.Vector3): [number, number, number] {
  return [v.x, -v.y, -v.z];
}

/**
 * Convert a row-major 3x3 rotation matrix from OpenCV to OpenGL via basis conjugation
 * (`S * R_cv * S`, where `S = diag(1, -1, -1)`).
 */
export function cvToGlRotation3(rCv: readonly number[]): number[] {
  return [
    rCv[0], -rCv[1], -rCv[2],
    -rCv[3], rCv[4], rCv[5],
    -rCv[6], rCv[7], rCv[8],
  ];
}

export interface EulerDegrees {
  pitchDeg: number;
  yawDeg: number;
  rollDeg: number;
}

/**
 * Extract Pitch (X), Yaw (Y), Roll (Z) in degrees using YXZ Euler order.
 * If `refRGl` is provided, computes relative rotation `R_rel = R_ref^T * R_curr`.
 * Uses module-level scratch matrices for zero Three.js object allocation per call.
 */
export function extractEulerDegrees(
  rGl: readonly number[],
  refRGl?: readonly number[] | null,
  out?: EulerDegrees,
): EulerDegrees {
  _mCurr.set(
    rGl[0], rGl[1], rGl[2],
    rGl[3], rGl[4], rGl[5],
    rGl[6], rGl[7], rGl[8],
  );

  let mFinal = _mCurr;
  if (refRGl && refRGl.length === 9) {
    _mRefT.set(
      refRGl[0], refRGl[3], refRGl[6],
      refRGl[1], refRGl[4], refRGl[7],
      refRGl[2], refRGl[5], refRGl[8],
    );
    _mRel.multiplyMatrices(_mRefT, _mCurr);
    mFinal = _mRel;
  }

  _m4Euler.setFromMatrix3(mFinal);
  _euler.setFromRotationMatrix(_m4Euler, 'YXZ');

  const pitchDeg = _euler.x * RAD_TO_DEG;
  const yawDeg = _euler.y * RAD_TO_DEG;
  const rollDeg = _euler.z * RAD_TO_DEG;

  if (out) {
    out.pitchDeg = pitchDeg;
    out.yawDeg = yawDeg;
    out.rollDeg = rollDeg;
    return out;
  }
  return { pitchDeg, yawDeg, rollDeg };
}

/**
 * Convert a 3D translation vector from OpenCV to OpenGL: t_gl = S * t_cv.
 */
export function cvToGlTranslation3(tCv: readonly number[]): [number, number, number] {
  return [tCv[0], -tCv[1], -tCv[2]];
}

/**
 * Write a row-major 3x3 rotation `rGl` and translation `tGl` into a Three.js Matrix4.
 * Accepts an optional destination `target` to avoid allocations in hot loops.
 */
export function poseToMatrix4(
  rGl: readonly number[],
  tGl: readonly number[],
  target: THREE.Matrix4 = new THREE.Matrix4(),
): THREE.Matrix4 {
  return target.set(
    rGl[0], rGl[1], rGl[2], tGl[0],
    rGl[3], rGl[4], rGl[5], tGl[1],
    rGl[6], rGl[7], rGl[8], tGl[2],
    0, 0, 0, 1,
  );
}

/**
 * Build a Three.js projection matrix from OpenCV pinhole intrinsics (fx, fy, cx, cy)
 * for a viewport of size (width, height).
 */
export function makePinholeProjectionMatrix(
  fx: number,
  fy: number,
  cx: number,
  cy: number,
  width: number,
  height: number,
  near = 0.01,
  far = 100.0,
  target: THREE.Matrix4 = new THREE.Matrix4(),
): THREE.Matrix4 {
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const a = (2 * fx) / safeW;
  const b = (2 * fy) / safeH;
  const c = 1 - (2 * cx) / safeW;
  const d = (2 * cy) / safeH - 1;
  const e = -(far + near) / (far - near);
  const f = (-2 * far * near) / (far - near);

  // Column-major set() takes row-major arguments in Three.js
  return target.set(
    a, 0, c, 0,
    0, b, d, 0,
    0, 0, e, f,
    0, 0, -1, 0,
  );
}
