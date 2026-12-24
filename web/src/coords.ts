import * as THREE from 'three';

/**
 * Coordinate conversion between:
 * - OpenCV / Vision convention: (+X right, +Y down, +Z forward)
 * - Three.js / OpenGL convention: (+X right, +Y up, -Z forward)
 *
 * Conversion matrix S = diag(1, -1, -1) (its own inverse).
 */

export function cvToGlVec3(x: number, y: number, z: number): THREE.Vector3 {
  return new THREE.Vector3(x, -y, -z);
}

export function glToCvVec3(v: THREE.Vector3): [number, number, number] {
  return [v.x, -v.y, -v.z];
}

/**
 * Convert a row-major 3x3 rotation matrix from OpenCV to OpenGL.
 *
 * - Camera-only flip (`S * R_cv`): converts vectors expressed in the OpenCV
 *   camera frame into the OpenGL camera frame while leaving the object's local
 *   axes in their original right-handed CAD convention.
 * - Full basis conjugation (`S * R_cv * S`): converts both camera and object
 *   frames by S = diag(1, -1, -1).
 */
export function cvToGlRotation3(rCv: readonly number[]): number[] {
  // S = diag(1, -1, -1)
  // Row 0: [ r00, -r01, -r02 ]
  // Row 1: [-r10,  r11,  r12 ]
  // Row 2: [-r20,  r21,  r22 ]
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
 */
export function extractEulerDegrees(
  rGl: readonly number[],
  refRGl?: readonly number[] | null,
): EulerDegrees {
  const mCurr = new THREE.Matrix3();
  mCurr.set(
    rGl[0], rGl[1], rGl[2],
    rGl[3], rGl[4], rGl[5],
    rGl[6], rGl[7], rGl[8],
  );

  let mFinal = mCurr;
  if (refRGl && refRGl.length === 9) {
    const mRefT = new THREE.Matrix3();
    mRefT.set(
      refRGl[0], refRGl[3], refRGl[6],
      refRGl[1], refRGl[4], refRGl[7],
      refRGl[2], refRGl[5], refRGl[8],
    );
    mFinal = mRefT.clone().multiply(mCurr);
  }

  const m4 = new THREE.Matrix4().setFromMatrix3(mFinal);
  const euler = new THREE.Euler().setFromRotationMatrix(m4, 'YXZ');
  const radToDeg = 180 / Math.PI;
  return {
    pitchDeg: euler.x * radToDeg,
    yawDeg: euler.y * radToDeg,
    rollDeg: euler.z * radToDeg,
  };
}

/**
 * Convert a 3D translation vector from OpenCV to OpenGL: t_gl = S * t_cv.
 */
export function cvToGlTranslation3(tCv: readonly number[]): [number, number, number] {
  return [tCv[0], -tCv[1], -tCv[2]];
}

/**
 * Build a Three.js Matrix4 from row-major 3x3 rotation `rGl` and translation `tGl`.
 */
export function poseToMatrix4(rGl: readonly number[], tGl: readonly number[]): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  m.set(
    rGl[0], rGl[1], rGl[2], tGl[0],
    rGl[3], rGl[4], rGl[5], tGl[1],
    rGl[6], rGl[7], rGl[8], tGl[2],
    0, 0, 0, 1,
  );
  return m;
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
): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  const a = (2 * fx) / width;
  const b = (2 * fy) / height;
  const c = 1 - (2 * cx) / width;
  const d = (2 * cy) / height - 1;
  const e = -(far + near) / (far - near);
  const f = (-2 * far * near) / (far - near);

  // Column-major set() takes row-major arguments in Three.js
  m.set(
    a, 0, c, 0,
    0, b, d, 0,
    0, 0, e, f,
    0, 0, -1, 0,
  );
  return m;
}
