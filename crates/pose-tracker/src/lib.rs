//! Real-time 6-DoF pose tracking crate for mobile CAD augmented reality.
//!
//! Provides:
//! - [`coords`]: OpenCV <-> Three.js coordinate conversions, camera intrinsics, SE(3) pose
//! - [`grayscale`]: Zero-copy RGBA->Grayscale with WASM `simd128` acceleration
//! - [`flow`]: Pyramidal Lucas-Kanade optical flow with Forward-Backward consistency check
//! - [`pnp`]: LO-RANSAC 6-DoF solver (`lambda-twist` P3P + `sqpnp`)
//! - [`refine`]: Huber-weighted `se(3)` Gauss-Newton (LM damped) pose refinement
//! - [`filter`]: SE(3) One-Euro Filter for smooth, low-latency pose output
//! - [`tracker`]: `PoseTracker` state machine with pre-allocated frame buffers

pub mod coords;
pub mod filter;
pub mod flow;
pub mod grayscale;
pub mod pnp;
pub mod refine;
pub mod tracker;

pub use coords::{CameraIntrinsics, Pose};
pub use filter::{OneEuroConfig, OneEuroPoseFilter};
pub use flow::{FlowConfig, OpticalFlowTracker};
pub use grayscale::rgba_to_gray;
pub use pnp::{solve_pnp_lo_ransac, PnpConfig, PnpResult};
pub use refine::{refine_pose_huber_gn, RefineConfig};
pub use tracker::{PoseTracker, TrackerConfig, TrackingState};

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Rotation3, Vector2, Vector3};
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    /// Synthetic 3D CAD point cloud + GT SE(3) pose + pinhole projection
    /// + Gaussian pixel noise + 30% gross outliers (hand/finger occlusion).
    /// Asserts LO-RANSAC + Huber GN recovers rot error < 1.0 deg and trans error < 2.0%.
    #[test]
    fn test_pnp_lo_ransac_huber_with_30pct_outliers() {
        let cam = CameraIntrinsics::default_for_size(640, 480);
        let gt_r = Rotation3::from_euler_angles(0.25, -0.35, 0.18);
        let gt_t = Vector3::new(0.08, -0.05, 0.65);
        let gt_pose = Pose::new(gt_r, gt_t);

        let mut rng = SmallRng::seed_from_u64(12345);
        let total = 80usize;
        let num_outliers = (total as f64 * 0.30) as usize;

        let mut pts_3d = Vec::with_capacity(total);
        let mut pts_2d = Vec::with_capacity(total);

        for i in 0..total {
            // Random 3D points on a CAD-sized bounding volume (0.3m x 0.3m x 0.25m).
            let p3 = Vector3::new(
                rng.gen_range(-0.15..0.15),
                rng.gen_range(-0.15..0.15),
                rng.gen_range(-0.12..0.12),
            );
            let p_cam = gt_pose.transform_point(&p3);
            let mut uv = cam.project(&p_cam).expect("in front of camera");

            if i < num_outliers {
                // Gross outlier (hand/finger occlusion or mismatched keypoint).
                uv.x += rng.gen_range(-180.0..180.0);
                uv.y += rng.gen_range(-140.0..140.0);
            } else {
                // Approximate Gaussian pixel noise (sigma ~ 0.6 px via CLT sum).
                let nx: f64 = (0..6).map(|_| rng.gen_range(-0.5..0.5)).sum::<f64>() * 0.8;
                let ny: f64 = (0..6).map(|_| rng.gen_range(-0.5..0.5)).sum::<f64>() * 0.8;
                uv.x += nx;
                uv.y += ny;
            }

            pts_3d.push(p3);
            pts_2d.push(uv);
        }

        let pnp_cfg = PnpConfig {
            max_iters: 250,
            inlier_thresh_px: 3.0,
            min_inliers: 10,
            lo_iters: 2,
            seed: 99,
        };
        let pnp_res = solve_pnp_lo_ransac(&pts_3d, &pts_2d, &cam, &pnp_cfg)
            .expect("LO-RANSAC should succeed with 30% outliers");

        let refined = refine_pose_huber_gn(
            &pnp_res.pose,
            &pts_3d,
            &pts_2d,
            Some(&pnp_res.inlier_mask),
            &cam,
            &RefineConfig::default(),
        );

        let rot_err = refined.rotation_error_deg(&gt_pose);
        let trans_err_pct = refined.relative_translation_error_pct(&gt_pose);

        println!(
            "LO-RANSAC + Huber GN: inliers={}/{}, rot_err={:.4} deg, trans_err={:.4}%, rmse={:.3} px",
            pnp_res.inlier_count, total, rot_err, trans_err_pct, pnp_res.rmse_px
        );

        assert!(
            rot_err < 1.0,
            "rotation error too high: {rot_err:.4} deg (limit 1.0 deg)"
        );
        assert!(
            trans_err_pct < 2.0,
            "translation error too high: {trans_err_pct:.4}% (limit 2.0%)"
        );
    }

    /// Generates a textured grayscale-like RGBA image with Gaussian-like blobs at given
    /// positions so Lucas-Kanade optical flow has strong corners to track.
    fn render_synthetic_rgba(width: usize, height: usize, centers: &[Vector2<f64>]) -> Vec<u8> {
        let mut rgba = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let mut val = 20.0_f64;
                for c in centers {
                    let dx = x as f64 - c.x;
                    let dy = y as f64 - c.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 < 225.0 {
                        val += 200.0 * (-d2 / 24.0).exp();
                    }
                }
                let u = val.clamp(0.0, 255.0) as u8;
                let idx = (y * width + x) * 4;
                rgba[idx] = u;
                rgba[idx + 1] = u;
                rgba[idx + 2] = u;
                rgba[idx + 3] = 255;
            }
        }
        rgba
    }

    #[test]
    fn test_optical_flow_and_tracker_synthetic_motion() {
        let w = 160u32;
        let h = 120u32;
        let cam = CameraIntrinsics::default_for_size(w, h);
        let gt0 = Pose::new(Rotation3::identity(), Vector3::new(0.0, 0.0, 1.0));
        let gt1 = Pose::new(Rotation3::identity(), Vector3::new(0.03, 0.015, 1.0));

        // Grid of 3D points well inside the image frame.
        let mut pts_3d = Vec::new();
        for iy in -2..=2 {
            for ix in -2..=2 {
                pts_3d.push(Vector3::new(ix as f64 * 0.12, iy as f64 * 0.10, 0.0));
            }
        }

        let kpts0: Vec<Vector2<f64>> = pts_3d
            .iter()
            .map(|p| cam.project(&gt0.transform_point(p)).unwrap())
            .collect();
        let kpts1: Vec<Vector2<f64>> = pts_3d
            .iter()
            .map(|p| cam.project(&gt1.transform_point(p)).unwrap())
            .collect();

        let rgba0 = render_synthetic_rgba(w as usize, h as usize, &kpts0);
        let rgba1 = render_synthetic_rgba(w as usize, h as usize, &kpts1);

        let mut tracker = PoseTracker::new(cam, 64, TrackerConfig::default());
        tracker.initialize(&rgba0, gt0, &pts_3d, &kpts0);
        assert_eq!(tracker.state(), TrackingState::Tracking);

        let (state, est_pose) = tracker.track_frame(&rgba1, 1.0 / 30.0);
        println!(
            "Tracker step: state={state:?}, est_t={:?}",
            est_pose.t.as_slice()
        );
        assert_eq!(state, TrackingState::Tracking);
        // Because of One-Euro smoothing, the tracked pose moves toward gt1 (x > 0, y > 0).
        assert!(est_pose.t.x > 0.005, "expected positive X motion, got {}", est_pose.t.x);
    }
}
