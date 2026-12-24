//! LO-RANSAC 6-DoF Perspective-n-Point (PnP) solver using `lambda-twist` (P3P)
//! and `sqpnp` (SQPnP) for local optimization and final polish.

use crate::coords::{CameraIntrinsics, Pose};
use cv_core::sample_consensus::Estimator;
use cv_core::{FeatureWorldMatch, Pose as CvPose, Projective, WorldPoint};
use glam::{Vec2, Vec3};
use lambda_twist::LambdaTwist;
use nalgebra::{Matrix3, Rotation3, Vector2, Vector3};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use sqpnp::Solver as SqpnpSolver;

/// Configuration for the LO-RANSAC PnP solver.
#[derive(Debug, Clone, Copy)]
pub struct PnpConfig {
    /// Maximum RANSAC iterations.
    pub max_iters: usize,
    /// Pixel reprojection error threshold to classify an inlier.
    pub inlier_thresh_px: f64,
    /// Minimum number of inliers required to accept a pose.
    pub min_inliers: usize,
    /// Maximum local-optimization (LO) iterations per new best model.
    pub lo_iters: usize,
    /// Deterministic PRNG seed for reproducible results.
    pub seed: u64,
}

impl Default for PnpConfig {
    fn default() -> Self {
        Self {
            max_iters: 200,
            inlier_thresh_px: 3.0,
            min_inliers: 6,
            lo_iters: 2,
            seed: 42,
        }
    }
}

/// Result of a LO-RANSAC PnP solve.
#[derive(Debug, Clone)]
pub struct PnpResult {
    pub pose: Pose,
    pub inlier_mask: Vec<bool>,
    pub inlier_count: usize,
    pub rmse_px: f64,
}

/// Solves 6-DoF pose from 3D-2D correspondences using LO-RANSAC:
/// 1. Sample 3 non-collinear correspondences.
/// 2. Compute up to 4 P3P hypotheses via `lambda-twist`.
/// 3. Select the hypothesis with positive depth (`Z > 0`) and lowest reprojection error.
/// 4. Score all correspondences and update best model.
/// 5. Locally optimize (LO) on the inlier set via `sqpnp`.
/// 6. Final `sqpnp` polish on all final inliers.
pub fn solve_pnp_lo_ransac(
    points_3d: &[Vector3<f64>],
    points_2d: &[Vector2<f64>],
    cam: &CameraIntrinsics,
    cfg: &PnpConfig,
) -> Option<PnpResult> {
    let n = points_3d.len();
    if n < cfg.min_inliers || n != points_2d.len() || n < 3 {
        return None;
    }

    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let thresh_sq = cfg.inlier_thresh_px * cfg.inlier_thresh_px;
    let solver = LambdaTwist::new();

    let mut best_pose: Option<Pose> = None;
    let mut best_inliers = 0usize;
    let mut best_score = f64::INFINITY;
    let mut best_mask = vec![false; n];
    let mut mask = vec![false; n];

    // Precompute normalized image coordinates (u - cx)/fx, (v - cy)/fy.
    let norm_2d: Vec<(f64, f64)> = points_2d
        .iter()
        .map(|p| ((p.x - cam.cx) / cam.fx, (p.y - cam.cy) / cam.fy))
        .collect();

    for _iter in 0..cfg.max_iters {
        let (i0, i1, i2) = match sample_three_non_collinear(n, points_3d, &mut rng) {
            Some(t) => t,
            None => continue,
        };

        let samples = [
            make_match(norm_2d[i0], points_3d[i0]),
            make_match(norm_2d[i1], points_3d[i1]),
            make_match(norm_2d[i2], points_3d[i2]),
        ];

        // Evaluate all returned P3P hypotheses (up to 4).
        for w2c in solver.estimate(samples.into_iter()) {
            let iso = w2c.isometry();
            let r_arr = iso.rotation.matrix();
            let t_arr = iso.translation.vector;
            let r_mat = Matrix3::new(
                r_arr[(0, 0)],
                r_arr[(0, 1)],
                r_arr[(0, 2)],
                r_arr[(1, 0)],
                r_arr[(1, 1)],
                r_arr[(1, 2)],
                r_arr[(2, 0)],
                r_arr[(2, 1)],
                r_arr[(2, 2)],
            );
            let t_vec = Vector3::new(t_arr.x, t_arr.y, t_arr.z);
            let pose = Pose::new(Rotation3::from_matrix_unchecked(r_mat), t_vec);

            // Check positive depth on the 3 sampled points.
            if pose.transform_point(&points_3d[i0]).z <= 1e-6
                || pose.transform_point(&points_3d[i1]).z <= 1e-6
                || pose.transform_point(&points_3d[i2]).z <= 1e-6
            {
                continue;
            }

            let (inliers, score) =
                score_pose(&pose, points_3d, points_2d, cam, thresh_sq, &mut mask);
            if inliers > best_inliers || (inliers == best_inliers && score < best_score) {
                best_inliers = inliers;
                best_score = score;
                best_pose = Some(pose);
                best_mask.copy_from_slice(&mask);

                // Local Optimization (LO) using SQPnP on current inlier set.
                if inliers >= 4 {
                    for _ in 0..cfg.lo_iters {
                        if let Some(lo_pose) =
                            solve_sqpnp_inliers(points_3d, &norm_2d, &best_mask)
                        {
                            let (lo_inliers, lo_score) = score_pose(
                                &lo_pose,
                                points_3d,
                                points_2d,
                                cam,
                                thresh_sq,
                                &mut mask,
                            );
                            if lo_inliers > best_inliers
                                || (lo_inliers == best_inliers && lo_score < best_score)
                            {
                                best_inliers = lo_inliers;
                                best_score = lo_score;
                                best_pose = Some(lo_pose);
                                best_mask.copy_from_slice(&mask);
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut pose = best_pose?;
    if best_inliers < cfg.min_inliers {
        return None;
    }

    // Final SQPnP polish on all inliers.
    if let Some(polished) = solve_sqpnp_inliers(points_3d, &norm_2d, &best_mask) {
        let (p_inliers, p_score) =
            score_pose(&polished, points_3d, points_2d, cam, thresh_sq, &mut mask);
        if p_inliers >= best_inliers || p_score < best_score {
            pose = polished;
            best_inliers = p_inliers;
            best_mask.copy_from_slice(&mask);
        }
    }

    // Compute inlier RMSE.
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for i in 0..n {
        if best_mask[i] {
            let p_cam = pose.transform_point(&points_3d[i]);
            if let Some(proj) = cam.project(&p_cam) {
                sum_sq += (proj - points_2d[i]).norm_squared();
                count += 1;
            }
        }
    }
    let rmse_px = if count > 0 {
        (sum_sq / count as f64).sqrt()
    } else {
        f64::INFINITY
    };

    Some(PnpResult {
        pose,
        inlier_mask: best_mask,
        inlier_count: best_inliers,
        rmse_px,
    })
}

#[inline]
fn make_match(
    norm_uv: (f64, f64),
    p3: Vector3<f64>,
) -> FeatureWorldMatch<cv_core::nalgebra::Unit<cv_core::nalgebra::Vector3<f64>>> {
    let bearing = cv_core::nalgebra::Unit::new_normalize(cv_core::nalgebra::Vector3::new(
        norm_uv.0, norm_uv.1, 1.0,
    ));
    FeatureWorldMatch(
        bearing,
        WorldPoint::from_point(cv_core::nalgebra::Point3::new(p3.x, p3.y, p3.z)),
    )
}

/// Runs SQPnP on the subset of correspondences where `mask[i] == true`.
fn solve_sqpnp_inliers(
    points_3d: &[Vector3<f64>],
    norm_2d: &[(f64, f64)],
    mask: &[bool],
) -> Option<Pose> {
    let mut pts3 = Vec::new();
    let mut pts2 = Vec::new();
    for i in 0..points_3d.len() {
        if mask[i] {
            let p = points_3d[i];
            pts3.push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
            let uv = norm_2d[i];
            pts2.push(Vec2::new(uv.0 as f32, uv.1 as f32));
        }
    }
    if pts3.len() < 3 {
        return None;
    }

    let mut solver = SqpnpSolver::<sqpnp::DefaultParameters>::new();
    solver.solve(&pts3, &pts2, None);
    let best = solver.best_solution()?;
    let rm = best.rotation_matrix();
    let tv = best.translation();
    let r_mat = Matrix3::new(
        rm.x_axis.x as f64,
        rm.y_axis.x as f64,
        rm.z_axis.x as f64,
        rm.x_axis.y as f64,
        rm.y_axis.y as f64,
        rm.z_axis.y as f64,
        rm.x_axis.z as f64,
        rm.y_axis.z as f64,
        rm.z_axis.z as f64,
    );
    let t_vec = Vector3::new(tv.x as f64, tv.y as f64, tv.z as f64);
    Some(Pose::new(Rotation3::from_matrix_unchecked(r_mat), t_vec))
}

/// Evaluates MSAC score and fills `mask` for a candidate pose.
fn score_pose(
    pose: &Pose,
    points_3d: &[Vector3<f64>],
    points_2d: &[Vector2<f64>],
    cam: &CameraIntrinsics,
    thresh_sq: f64,
    mask: &mut [bool],
) -> (usize, f64) {
    let mut inliers = 0usize;
    let mut score = 0.0;
    for i in 0..points_3d.len() {
        let p_cam = pose.transform_point(&points_3d[i]);
        if p_cam.z <= 1e-6 {
            mask[i] = false;
            score += thresh_sq;
            continue;
        }
        if let Some(proj) = cam.project(&p_cam) {
            let e_sq = (proj - points_2d[i]).norm_squared();
            if e_sq < thresh_sq {
                mask[i] = true;
                inliers += 1;
                score += e_sq;
            } else {
                mask[i] = false;
                score += thresh_sq;
            }
        } else {
            mask[i] = false;
            score += thresh_sq;
        }
    }
    (inliers, score)
}

/// Samples 3 distinct, non-collinear 3D point indices.
fn sample_three_non_collinear(
    n: usize,
    points_3d: &[Vector3<f64>],
    rng: &mut SmallRng,
) -> Option<(usize, usize, usize)> {
    for _ in 0..16 {
        let i0 = rng.gen_range(0..n);
        let i1 = rng.gen_range(0..n);
        let i2 = rng.gen_range(0..n);
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let v1 = points_3d[i1] - points_3d[i0];
        let v2 = points_3d[i2] - points_3d[i0];
        if v1.cross(&v2).norm_squared() > 1e-8 {
            return Some((i0, i1, i2));
        }
    }
    None
}
