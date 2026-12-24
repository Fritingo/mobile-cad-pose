//! Pyramidal Lucas-Kanade optical flow with Forward-Backward consistency check.
//!
//! Wraps `optical-flow-lk` and maintains pre-allocated grayscale/pyramid buffers
//! so steady-state frame-to-frame tracking performs zero per-frame heap allocations.

use image::GrayImage;
use nalgebra::Vector2;
use optical_flow_lk::{
    build_pyramid_into, calc_optical_flow_fb, TrackParams, TrackStatus, DEFAULT_MIN_EIGEN_THRESHOLD,
};

/// Configuration for Forward-Backward validated pyramidal LK tracking.
#[derive(Debug, Clone, Copy)]
pub struct FlowConfig {
    /// Half-window radius for LK patch (window size = `2 * win_radius + 1`).
    pub win_radius: usize,
    /// Number of pyramid levels.
    pub levels: usize,
    /// Maximum Gauss-Newton iterations per pyramid level.
    pub max_iters: usize,
    /// Maximum allowed Forward-Backward round-trip error in pixels.
    pub fb_thresh_px: f64,
    /// Pixel border margin where tracked points are rejected.
    pub border_margin_px: f64,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            win_radius: 7,
            levels: 3,
            max_iters: 15,
            fb_thresh_px: 1.5,
            border_margin_px: 2.0,
        }
    }
}

/// Reusable pyramidal LK optical flow tracker with Forward-Backward filtering.
pub struct OpticalFlowTracker {
    width: usize,
    height: usize,
    config: FlowConfig,
    prev_img: GrayImage,
    curr_img: GrayImage,
    prev_pyramid: Vec<GrayImage>,
    curr_pyramid: Vec<GrayImage>,
    prev_pts_f32: Vec<(f32, f32)>,
}

impl OpticalFlowTracker {
    /// Creates a new tracker pre-allocated for `width x height` frames and up to `max_points`.
    pub fn new(width: usize, height: usize, max_points: usize, config: FlowConfig) -> Self {
        let prev_img = GrayImage::new(width as u32, height as u32);
        let curr_img = GrayImage::new(width as u32, height as u32);
        Self {
            width,
            height,
            config,
            prev_img,
            curr_img,
            prev_pyramid: Vec::with_capacity(config.levels),
            curr_pyramid: Vec::with_capacity(config.levels),
            prev_pts_f32: Vec::with_capacity(max_points),
        }
    }

    /// Tracks `prev_pts` from `prev_gray` to `curr_gray`, applying a Forward-Backward
    /// consistency check (`||p_fwd_bwd - p_orig|| < fb_thresh_px`) and bounds check.
    ///
    /// Writes tracked positions into `out_pts` and boolean validity flags into `out_valid`.
    /// Both output buffers are cleared and resized to `prev_pts.len()` without reallocating
    /// if they already have sufficient capacity.
    pub fn track_fb(
        &mut self,
        prev_gray: &[u8],
        curr_gray: &[u8],
        prev_pts: &[Vector2<f64>],
        out_pts: &mut Vec<Vector2<f64>>,
        out_valid: &mut Vec<bool>,
    ) {
        let n = prev_pts.len();
        out_pts.clear();
        out_valid.clear();
        out_pts.resize(n, Vector2::zeros());
        out_valid.resize(n, false);

        if n == 0 {
            return;
        }

        let w = self.width;
        let h = self.height;
        assert_eq!(prev_gray.len(), w * h, "prev_gray size mismatch");
        assert_eq!(curr_gray.len(), w * h, "curr_gray size mismatch");

        self.prev_img.copy_from_slice(prev_gray);
        self.curr_img.copy_from_slice(curr_gray);
        build_pyramid_into(&self.prev_img, self.config.levels, &mut self.prev_pyramid);
        build_pyramid_into(&self.curr_img, self.config.levels, &mut self.curr_pyramid);

        self.prev_pts_f32.clear();
        for p in prev_pts {
            self.prev_pts_f32.push((p.x as f32, p.y as f32));
        }

        let params = TrackParams {
            window_size: 2 * self.config.win_radius + 1,
            max_iterations: self.config.max_iters,
            min_eigen_threshold: DEFAULT_MIN_EIGEN_THRESHOLD,
        };

        let results = calc_optical_flow_fb(
            &self.prev_pyramid,
            &self.curr_pyramid,
            &self.prev_pts_f32,
            None,
            params,
            self.config.fb_thresh_px as f32,
        );

        let margin = self.config.border_margin_px;
        let max_x = w as f64 - margin;
        let max_y = h as f64 - margin;

        for (i, r) in results.iter().enumerate() {
            if r.status == TrackStatus::Tracked {
                let x = r.pos.0 as f64;
                let y = r.pos.1 as f64;
                if x >= margin && y >= margin && x < max_x && y < max_y {
                    out_pts[i] = Vector2::new(x, y);
                    out_valid[i] = true;
                }
            }
        }
    }
}
