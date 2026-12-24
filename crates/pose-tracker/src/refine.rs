//! Huber-weighted `se(3)` Gauss-Newton (Levenberg-Marquardt damped) pose refinement.
//!
//! Uses **left-perturbation** on SE(3):
//! ```text
//! T <- exp(xi) * T,   xi = [rho; omega] in R^6
//! ```
//! where `rho` is the translational tangent component and `omega` is the rotational
//! tangent component (`p' = p + rho + omega x p` to first order).
//!
//! All linear algebra uses stack-allocated `SMatrix<f64, 6, 6>` and `SVector<f64, 6>`
//! for zero heap allocations.

use crate::coords::{CameraIntrinsics, Pose};
use nalgebra::{Matrix3, Rotation3, SMatrix, SVector, Vector2, Vector3};

/// Configuration for Huber-weighted `se(3)` refinement.
#[derive(Debug, Clone, Copy)]
pub struct RefineConfig {
    /// Maximum Gauss-Newton / LM iterations.
    pub max_iters: usize,
    /// Huber robust loss transition threshold in pixels.
    pub huber_delta_px: f64,
    /// Initial Levenberg-Marquardt damping factor.
    pub lm_lambda: f64,
    /// Step-norm convergence threshold.
    pub step_eps: f64,
}

impl Default for RefineConfig {
    fn default() -> Self {
        Self {
            max_iters: 15,
            huber_delta_px: 2.0,
            lm_lambda: 1e-4,
            step_eps: 1e-7,
        }
    }
}

/// Refines `init_pose` against 3D-2D correspondences using Huber-weighted
/// `se(3)` Gauss-Newton with Levenberg-Marquardt damping.
pub fn refine_pose_huber_gn(
    init_pose: &Pose,
    points_3d: &[Vector3<f64>],
    points_2d: &[Vector2<f64>],
    inlier_mask: Option<&[bool]>,
    cam: &CameraIntrinsics,
    cfg: &RefineConfig,
) -> Pose {
    let mut pose = *init_pose;
    let mut lambda = cfg.lm_lambda;
    let delta = cfg.huber_delta_px;

    let mut prev_cost = compute_huber_cost(&pose, points_3d, points_2d, inlier_mask, cam, delta);

    for _ in 0..cfg.max_iters {
        let mut h = SMatrix::<f64, 6, 6>::zeros();
        let mut g = SVector::<f64, 6>::zeros();

        for i in 0..points_3d.len() {
            if let Some(mask) = inlier_mask {
                if !mask[i] {
                    continue;
                }
            }

            let p_cam = pose.transform_point(&points_3d[i]);
            if p_cam.z <= 1e-6 {
                continue;
            }

            let proj = match cam.project(&p_cam) {
                Some(p) => p,
                None => continue,
            };

            // Residual r = proj(T * P) - p_obs
            let r = proj - points_2d[i];
            let err_norm = r.norm();
            let weight = if err_norm <= delta {
                1.0
            } else {
                delta / err_norm
            };

            // Analytical 2x6 projection Jacobian w.r.t. left-perturbation xi = [rho; omega]:
            //   d(p_cam)/d(rho)   = I_3
            //   d(p_cam)/d(omega) = -[p_cam]_x
            //   d(u,v)/d(p_cam)   = [[fx/z, 0, -fx*x/z^2],
            //                        [0, fy/z, -fy*y/z^2]]
            let x = p_cam.x;
            let y = p_cam.y;
            let z = p_cam.z;
            let inv_z = 1.0 / z;
            let inv_z2 = inv_z * inv_z;

            let j0 = SVector::<f64, 6>::new(
                cam.fx * inv_z,
                0.0,
                -cam.fx * x * inv_z2,
                -cam.fx * x * y * inv_z2,
                cam.fx * (1.0 + x * x * inv_z2),
                -cam.fx * y * inv_z,
            );
            let j1 = SVector::<f64, 6>::new(
                0.0,
                cam.fy * inv_z,
                -cam.fy * y * inv_z2,
                -cam.fy * (1.0 + y * y * inv_z2),
                cam.fy * x * y * inv_z2,
                cam.fy * x * inv_z,
            );

            h += weight * (j0 * j0.transpose() + j1 * j1.transpose());
            g += weight * (j0 * r.x + j1 * r.y);
        }

        // Apply LM damping to the diagonal of H.
        let mut h_damped = h;
        for k in 0..6 {
            h_damped[(k, k)] += lambda * (h[(k, k)].max(1.0));
        }

        let cholesky = match h_damped.cholesky() {
            Some(c) => c,
            None => {
                lambda *= 10.0;
                continue;
            }
        };

        let xi = -cholesky.solve(&g);
        if xi.norm() < cfg.step_eps {
            break;
        }

        let candidate = left_apply_se3(&xi, &pose);
        let cand_cost = compute_huber_cost(&candidate, points_3d, points_2d, inlier_mask, cam, delta);

        if cand_cost < prev_cost {
            pose = candidate;
            prev_cost = cand_cost;
            lambda = (lambda * 0.5).max(1e-9);
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    pose
}

/// Computes total Huber loss across active correspondences.
fn compute_huber_cost(
    pose: &Pose,
    points_3d: &[Vector3<f64>],
    points_2d: &[Vector2<f64>],
    inlier_mask: Option<&[bool]>,
    cam: &CameraIntrinsics,
    delta: f64,
) -> f64 {
    let mut cost = 0.0;
    for i in 0..points_3d.len() {
        if let Some(mask) = inlier_mask {
            if !mask[i] {
                continue;
            }
        }
        let p_cam = pose.transform_point(&points_3d[i]);
        if let Some(proj) = cam.project(&p_cam) {
            let e = (proj - points_2d[i]).norm();
            if e <= delta {
                cost += 0.5 * e * e;
            } else {
                cost += delta * (e - 0.5 * delta);
            }
        }
    }
    cost
}

/// Applies left-perturbation `T' = exp(xi) * T` where `xi = [rho; omega]`.
fn left_apply_se3(xi: &SVector<f64, 6>, pose: &Pose) -> Pose {
    let rho = Vector3::new(xi[0], xi[1], xi[2]);
    let omega = Vector3::new(xi[3], xi[4], xi[5]);
    let d_r = so3_exp(&omega);
    let r_new = d_r * pose.r;
    let t_new = d_r * pose.t + rho;
    Pose::new(r_new, t_new)
}

/// Exponential map `so(3) -> SO(3)` using Rodrigues' formula.
fn so3_exp(omega: &Vector3<f64>) -> Rotation3<f64> {
    let theta = omega.norm();
    if theta < 1e-10 {
        let skew = Matrix3::new(
            0.0, -omega.z, omega.y, omega.z, 0.0, -omega.x, -omega.y, omega.x, 0.0,
        );
        return Rotation3::from_matrix_unchecked(Matrix3::identity() + skew);
    }
    let axis = omega / theta;
    let s = theta.sin();
    let c = theta.cos();
    let k = Matrix3::new(
        0.0, -axis.z, axis.y, axis.z, 0.0, -axis.x, -axis.y, axis.x, 0.0,
    );
    let r = Matrix3::identity() + k * s + (k * k) * (1.0 - c);
    Rotation3::from_matrix_unchecked(r)
}
