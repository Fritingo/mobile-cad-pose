//! Coordinate system conversions and pinhole camera model.
//!
//! # Coordinate Frame Conventions
//!
//! This crate operates internally in the **OpenCV camera convention**:
//! - `+X` points **right**
//! - `+Y` points **down**
//! - `+Z` points **forward** (into the scene / along the optical axis)
//!
//! WebGL / **Three.js camera convention** uses:
//! - `+X` points **right**
//! - `+Y` points **up**
//! - `-Z` points **forward** (`+Z` points toward the viewer)
//!
//! The two frames are related by the involutory orthogonal diagonal matrix:
//! ```text
//! S = diag(1, -1, -1)   (note: S = S^T = S^-1, det(S) = +1, a 180° rotation about X)
//! ```
//!
//! For a 3D point `p` in camera space:
//! ```text
//! p_three = S * p_cv
//! p_cv    = S * p_three
//! ```
//! For a rigid pose `(R, t)` mapping object/world points into camera space
//! (`p_cam = R * p_obj + t`):
//! ```text
//! R_three = S * R_cv * S
//! t_three = S * t_cv
//! ```
//! Wait: if `p_obj` itself stays in the same world/CAD frame (e.g. OpenCV-aligned or
//! arbitrary right-handed CAD frame), only the camera frame flips via left-multiplication:
//! `p_cam_three = S * p_cam_cv = S * (R_cv * p_obj + t_cv) = (S * R_cv) * p_obj + (S * t_cv)`.
//! When **both** object and camera frames are converted (similarity transform):
//! `R_three = S * R_cv * S`, `t_three = S * t_cv`.
//! We provide both [`Pose::to_threejs`] (similarity transform `S * R * S, S * t`) and
//! [`Pose::to_threejs_camera_only`] (`S * R, S * t`) for clarity.

use nalgebra::{Matrix3, Rotation3, UnitVector3, Vector2, Vector3};

/// Diagonal flip matrix `S = diag(1, -1, -1)` between OpenCV and Three.js frames.
#[inline]
pub fn cv_three_flip() -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0))
}

/// Converts a 3D point or direction vector between OpenCV (`+X right, +Y down, +Z forward`)
/// and Three.js (`+X right, +Y up, -Z forward`). Since `S = diag(1, -1, -1)` is self-inverse,
/// the same function converts in both directions.
#[inline]
pub fn cv_to_three_vec(v: Vector3<f64>) -> Vector3<f64> {
    Vector3::new(v.x, -v.y, -v.z)
}

/// Inverse of [`cv_to_three_vec`] (identical since `S * S = I`).
#[inline]
pub fn three_to_cv_vec(v: Vector3<f64>) -> Vector3<f64> {
    cv_to_three_vec(v)
}

/// Rigid 6-DoF SE(3) pose representing `p_cam = R * p_obj + t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    /// Orthonormal rotation matrix in SO(3).
    pub r: Rotation3<f64>,
    /// Translation vector in meters (or CAD units).
    pub t: Vector3<f64>,
}

impl Pose {
    /// Identity pose (`R = I`, `t = 0`).
    #[inline]
    pub fn identity() -> Self {
        Self {
            r: Rotation3::identity(),
            t: Vector3::zeros(),
        }
    }

    /// Creates a new pose from rotation and translation.
    #[inline]
    pub fn new(r: Rotation3<f64>, t: Vector3<f64>) -> Self {
        Self { r, t }
    }

    /// Transforms a 3D point from object frame to camera frame: `R * p + t`.
    #[inline]
    pub fn transform_point(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.r * p + self.t
    }

    /// Converts pose between OpenCV and Three.js using the similarity transform
    /// `R' = S * R * S`, `t' = S * t` with `S = diag(1, -1, -1)`.
    /// Because `S` is a proper rotation (180° around X, `det(S) = +1`), `R'` remains in SO(3).
    #[inline]
    pub fn to_threejs(&self) -> Self {
        let s = cv_three_flip();
        let r_mat = s * self.r.matrix() * s;
        Self {
            r: Rotation3::from_matrix_unchecked(r_mat),
            t: cv_to_three_vec(self.t),
        }
    }

    /// Inverse of [`Self::to_threejs`] (identical because `S = S^-1`).
    #[inline]
    pub fn from_threejs(&self) -> Self {
        self.to_threejs()
    }

    /// Converts only the camera output frame from OpenCV to Three.js:
    /// `R' = S * R`, `t' = S * t` (keeps object/CAD coordinates unchanged).
    #[inline]
    pub fn to_threejs_camera_only(&self) -> Self {
        let s = cv_three_flip();
        let r_mat = s * self.r.matrix();
        Self {
            r: Rotation3::from_matrix_unchecked(r_mat),
            t: cv_to_three_vec(self.t),
        }
    }

    /// Computes geodesic rotation error in degrees between `self` and `other`.
    pub fn rotation_error_deg(&self, other: &Pose) -> f64 {
        let rel = self.r.transpose() * other.r;
        let trace = rel.matrix().trace();
        let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
        cos_theta.acos().to_degrees()
    }

    /// Computes Euclidean translation error between `self` and `other`.
    pub fn translation_error(&self, other: &Pose) -> f64 {
        (self.t - other.t).norm()
    }

    /// Computes relative translation error as a percentage of `gt.t.norm()`
    /// (falls back to absolute error when `gt.t.norm() < 1e-9`).
    pub fn relative_translation_error_pct(&self, gt: &Pose) -> f64 {
        let err = self.translation_error(gt);
        let denom = gt.t.norm();
        if denom > 1e-9 {
            (err / denom) * 100.0
        } else {
            err * 100.0
        }
    }
}

/// Pinhole camera intrinsics in OpenCV pixel coordinates (origin at top-left).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
}

impl CameraIntrinsics {
    /// Constructs default mobile camera intrinsics:
    /// `fx = fy = 0.8 * max(width, height)`, `cx = width / 2`, `cy = height / 2`.
    pub fn default_for_size(width: u32, height: u32) -> Self {
        let f = 0.8 * (width.max(height) as f64);
        Self {
            fx: f,
            fy: f,
            cx: width as f64 * 0.5,
            cy: height as f64 * 0.5,
            width,
            height,
        }
    }

    /// Constructs explicit intrinsics.
    pub fn new(fx: f64, fy: f64, cx: f64, cy: f64, width: u32, height: u32) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            width,
            height,
        }
    }

    /// Projects a 3D point in OpenCV camera coordinates onto the 2D image plane.
    /// Returns `None` if the point lies behind or on the camera plane (`Z <= 1e-9`).
    #[inline]
    pub fn project(&self, p_cam: &Vector3<f64>) -> Option<Vector2<f64>> {
        if p_cam.z <= 1e-9 {
            return None;
        }
        let inv_z = 1.0 / p_cam.z;
        Some(Vector2::new(
            self.fx * p_cam.x * inv_z + self.cx,
            self.fy * p_cam.y * inv_z + self.cy,
        ))
    }

    /// Unprojects a 2D pixel coordinate to a unit bearing vector in OpenCV camera space.
    #[inline]
    pub fn unproject_bearing(&self, px: &Vector2<f64>) -> UnitVector3<f64> {
        let x = (px.x - self.cx) / self.fx;
        let y = (px.y - self.cy) / self.fy;
        UnitVector3::new_normalize(Vector3::new(x, y, 1.0))
    }

    /// Returns `true` if a 2D pixel coordinate lies strictly inside `[0, width) x [0, height)`.
    #[inline]
    pub fn in_bounds(&self, px: &Vector2<f64>, margin: f64) -> bool {
        px.x >= margin
            && px.y >= margin
            && px.x < (self.width as f64 - margin)
            && px.y < (self.height as f64 - margin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cv_three_round_trip() {
        let p = Vector3::new(1.25, -3.5, 4.75);
        let p_three = cv_to_three_vec(p);
        assert_eq!(p_three, Vector3::new(1.25, 3.5, -4.75));
        let p_back = three_to_cv_vec(p_three);
        assert!((p_back - p).norm() < 1e-12);

        let r = Rotation3::from_euler_angles(0.3, -0.5, 1.1);
        let t = Vector3::new(0.2, -0.4, 1.8);
        let pose = Pose::new(r, t);
        let pose_three = pose.to_threejs();
        // Verify determinant stays +1 (proper rotation in SO(3)).
        assert!((pose_three.r.matrix().determinant() - 1.0).abs() < 1e-12);
        let pose_back = pose_three.from_threejs();
        assert!(pose.rotation_error_deg(&pose_back) < 1e-10);
        assert!(pose.translation_error(&pose_back) < 1e-12);
    }

    #[test]
    fn test_project_unproject_round_trip() {
        let cam = CameraIntrinsics::default_for_size(640, 480);
        let p_cam = Vector3::new(0.3, -0.2, 2.0);
        let px = cam.project(&p_cam).expect("in front of camera");
        let bearing = cam.unproject_bearing(&px);
        let expected = p_cam.normalize();
        assert!((bearing.into_inner() - expected).norm() < 1e-12);
    }
}
