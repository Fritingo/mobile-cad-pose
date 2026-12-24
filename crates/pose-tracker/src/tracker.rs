//! `PoseTracker` state machine orchestrating grayscale conversion, optical flow,
//! LO-RANSAC PnP, Huber `se(3)` refinement, and SE(3) One-Euro smoothing.

use crate::coords::{CameraIntrinsics, Pose};
use crate::filter::{OneEuroConfig, OneEuroPoseFilter};
use crate::flow::{FlowConfig, OpticalFlowTracker};
use crate::grayscale::rgba_to_gray;
use crate::pnp::{solve_pnp_lo_ransac, PnpConfig};
use crate::refine::{refine_pose_huber_gn, RefineConfig};
use nalgebra::{Vector2, Vector3};

/// Tracking state machine states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingState {
    /// Waiting for initial pose and 3D-2D keypoints.
    Init,
    /// Actively tracking keypoints frame-to-frame.
    Tracking,
    /// Tracking lost; caller should trigger relocalization.
    Lost,
}

/// Configuration for `PoseTracker`.
#[derive(Debug, Clone, Copy)]
pub struct TrackerConfig {
    pub flow: FlowConfig,
    pub pnp: PnpConfig,
    pub refine: RefineConfig,
    pub filter: OneEuroConfig,
    /// Minimum inlier count to stay in `Tracking` state.
    pub min_inliers: usize,
    /// Minimum inlier ratio (`inliers / total_points`) to stay in `Tracking` state.
    pub min_inlier_ratio: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            flow: FlowConfig::default(),
            pnp: PnpConfig::default(),
            refine: RefineConfig::default(),
            filter: OneEuroConfig::default(),
            min_inliers: 8,
            min_inlier_ratio: 0.35,
        }
    }
}

/// Real-time 6-DoF pose tracker with pre-allocated frame buffers.
pub struct PoseTracker {
    cam: CameraIntrinsics,
    cfg: TrackerConfig,
    state: TrackingState,
    pose: Pose,
    filter: OneEuroPoseFilter,
    flow: OpticalFlowTracker,

    // Pre-allocated frame buffers (zero steady-state allocations).
    prev_gray: Vec<u8>,
    curr_gray: Vec<u8>,
    keypoints_2d: Vec<Vector2<f64>>,
    next_keypoints_2d: Vec<Vector2<f64>>,
    points_3d: Vec<Vector3<f64>>,
    valid_mask: Vec<bool>,
    inlier_mask: Vec<bool>,
    last_inliers: usize,
    last_inlier_ratio: f64,
}

impl PoseTracker {
    /// Creates a new tracker pre-allocated for `cam.width x cam.height` frames.
    pub fn new(cam: CameraIntrinsics, max_points: usize, cfg: TrackerConfig) -> Self {
        let w = cam.width as usize;
        let h = cam.height as usize;
        let pixels = w * h;
        Self {
            cam,
            cfg,
            state: TrackingState::Init,
            pose: Pose::identity(),
            filter: OneEuroPoseFilter::new(cfg.filter),
            flow: OpticalFlowTracker::new(w, h, max_points, cfg.flow),
            prev_gray: vec![0u8; pixels],
            curr_gray: vec![0u8; pixels],
            keypoints_2d: Vec::with_capacity(max_points),
            next_keypoints_2d: Vec::with_capacity(max_points),
            points_3d: Vec::with_capacity(max_points),
            valid_mask: Vec::with_capacity(max_points),
            inlier_mask: Vec::with_capacity(max_points),
            last_inliers: 0,
            last_inlier_ratio: 0.0,
        }
    }

    /// Returns current tracking state.
    pub fn state(&self) -> TrackingState {
        self.state
    }

    /// Returns the latest filtered pose.
    pub fn pose(&self) -> Pose {
        self.pose
    }

    /// Returns the inlier count from the latest `initialize()` or `track_frame()` call.
    pub fn last_inliers(&self) -> usize {
        self.last_inliers
    }

    /// Returns the inlier ratio from the latest `initialize()` or `track_frame()` call.
    pub fn last_inlier_ratio(&self) -> f64 {
        self.last_inlier_ratio
    }

    /// Returns the currently tracked 2D keypoints.
    pub fn keypoints_2d(&self) -> &[Vector2<f64>] {
        &self.keypoints_2d
    }

    /// Returns the inlier mask aligned with `keypoints_2d()`.
    pub fn inlier_mask(&self) -> &[bool] {
        &self.inlier_mask
    }

    /// Initializes (or re-initializes) the tracker with a known pose and 3D-2D correspondences.
    pub fn initialize(
        &mut self,
        rgba: &[u8],
        init_pose: Pose,
        points_3d: &[Vector3<f64>],
        keypoints_2d: &[Vector2<f64>],
    ) {
        assert_eq!(points_3d.len(), keypoints_2d.len());
        rgba_to_gray(rgba, &mut self.prev_gray);
        self.pose = init_pose;
        self.filter.reset();
        let _ = self.filter.filter(&init_pose, 1.0 / 30.0);

        self.points_3d.clear();
        self.points_3d.extend_from_slice(points_3d);
        self.keypoints_2d.clear();
        self.keypoints_2d.extend_from_slice(keypoints_2d);
        self.inlier_mask.clear();
        self.inlier_mask.resize(points_3d.len(), true);
        self.last_inliers = points_3d.len();
        self.last_inlier_ratio = if points_3d.is_empty() { 0.0 } else { 1.0 };
        self.state = TrackingState::Tracking;
    }

    /// Tracks the next RGBA frame and returns the updated state and filtered pose.
    /// Automatically transitions to `TrackingState::Lost` if inlier count or ratio
    /// drops below the configured thresholds.
    pub fn track_frame(&mut self, rgba: &[u8], dt: f64) -> (TrackingState, Pose) {
        if self.state != TrackingState::Tracking || self.keypoints_2d.is_empty() {
            self.last_inliers = 0;
            self.last_inlier_ratio = 0.0;
            self.state = TrackingState::Lost;
            return (self.state, self.pose);
        }

        rgba_to_gray(rgba, &mut self.curr_gray);

        self.flow.track_fb(
            &self.prev_gray,
            &self.curr_gray,
            &self.keypoints_2d,
            &mut self.next_keypoints_2d,
            &mut self.valid_mask,
        );

        // Compact surviving correspondences in-place.
        let mut write = 0usize;
        for read in 0..self.keypoints_2d.len() {
            if self.valid_mask[read] {
                self.points_3d[write] = self.points_3d[read];
                self.keypoints_2d[write] = self.next_keypoints_2d[read];
                write += 1;
            }
        }
        self.points_3d.truncate(write);
        self.keypoints_2d.truncate(write);

        let total_pts = self.keypoints_2d.len();
        if total_pts < self.cfg.min_inliers {
            self.last_inliers = total_pts;
            self.last_inlier_ratio = 0.0;
            self.state = TrackingState::Lost;
            std::mem::swap(&mut self.prev_gray, &mut self.curr_gray);
            return (self.state, self.pose);
        }

        // Solve PnP with LO-RANSAC and refine with Huber se(3) Gauss-Newton.
        let pnp_res = match solve_pnp_lo_ransac(
            &self.points_3d,
            &self.keypoints_2d,
            &self.cam,
            &self.cfg.pnp,
        ) {
            Some(r) => r,
            None => {
                self.last_inliers = 0;
                self.last_inlier_ratio = 0.0;
                self.state = TrackingState::Lost;
                std::mem::swap(&mut self.prev_gray, &mut self.curr_gray);
                return (self.state, self.pose);
            }
        };

        let inlier_ratio = pnp_res.inlier_count as f64 / total_pts as f64;
        self.last_inliers = pnp_res.inlier_count;
        self.last_inlier_ratio = inlier_ratio;
        if pnp_res.inlier_count < self.cfg.min_inliers
            || inlier_ratio < self.cfg.min_inlier_ratio
        {
            self.state = TrackingState::Lost;
            std::mem::swap(&mut self.prev_gray, &mut self.curr_gray);
            return (self.state, self.pose);
        }

        let refined = refine_pose_huber_gn(
            &pnp_res.pose,
            &self.points_3d,
            &self.keypoints_2d,
            Some(&pnp_res.inlier_mask),
            &self.cam,
            &self.cfg.refine,
        );

        self.inlier_mask.clear();
        self.inlier_mask.extend_from_slice(&pnp_res.inlier_mask);
        self.pose = self.filter.filter(&refined, dt);
        self.state = TrackingState::Tracking;

        std::mem::swap(&mut self.prev_gray, &mut self.curr_gray);
        (self.state, self.pose)
    }
}
