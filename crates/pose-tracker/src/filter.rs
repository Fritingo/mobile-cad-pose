//! SE(3) One-Euro Filter for smooth, low-latency 6-DoF pose output.
//!
//! Applies adaptive cutoff low-pass filtering independently to:
//! - Translation in `R^3`
//! - Rotation in `SO(3)` using geodesic log/slerp (`UnitQuaternion::slerp`)

use crate::coords::Pose;
use nalgebra::{Rotation3, UnitQuaternion, Vector3};

/// Configuration for the SE(3) One-Euro Filter.
#[derive(Debug, Clone, Copy)]
pub struct OneEuroConfig {
    /// Minimum cutoff frequency (Hz) when stationary (lower = smoother).
    pub min_cutoff: f64,
    /// Speed coefficient (higher = faster response to rapid motion).
    pub beta: f64,
    /// Cutoff frequency (Hz) for the derivative estimator.
    pub d_cutoff: f64,
}

impl Default for OneEuroConfig {
    fn default() -> Self {
        Self {
            min_cutoff: 1.5,
            beta: 0.05,
            d_cutoff: 1.0,
        }
    }
}

/// Stateful SE(3) One-Euro Filter.
#[derive(Debug, Clone)]
pub struct OneEuroPoseFilter {
    cfg: OneEuroConfig,
    prev_pose: Option<Pose>,
    prev_dx_t: Vector3<f64>,
    prev_dx_r: f64,
}

impl OneEuroPoseFilter {
    /// Creates a new filter with the given parameters.
    pub fn new(cfg: OneEuroConfig) -> Self {
        Self {
            cfg,
            prev_pose: None,
            prev_dx_t: Vector3::zeros(),
            prev_dx_r: 0.0,
        }
    }

    /// Resets filter history (e.g. when relocalizing after tracking loss).
    pub fn reset(&mut self) {
        self.prev_pose = None;
        self.prev_dx_t = Vector3::zeros();
        self.prev_dx_r = 0.0;
    }

    /// Filters a new pose measurement with frame delta time `dt` (in seconds).
    pub fn filter(&mut self, measurement: &Pose, dt: f64) -> Pose {
        let dt = dt.max(1e-6);
        let prev = match self.prev_pose {
            Some(p) => p,
            None => {
                self.prev_pose = Some(*measurement);
                return *measurement;
            }
        };

        // --- Translation R^3 ---
        let raw_dx_t = (measurement.t - prev.t) / dt;
        let a_d = alpha(self.cfg.d_cutoff, dt);
        let dx_t = self.prev_dx_t + a_d * (raw_dx_t - self.prev_dx_t);
        self.prev_dx_t = dx_t;

        let cutoff_t = self.cfg.min_cutoff + self.cfg.beta * dx_t.norm();
        let a_t = alpha(cutoff_t, dt);
        let t_out = prev.t + a_t * (measurement.t - prev.t);

        // --- Rotation SO(3) via geodesic angle + quaternion slerp ---
        let q_prev = UnitQuaternion::from_rotation_matrix(&prev.r);
        let mut q_meas = UnitQuaternion::from_rotation_matrix(&measurement.r);
        // Ensure shortest-path hemisphere.
        if q_prev.coords.dot(&q_meas.coords) < 0.0 {
            q_meas = UnitQuaternion::new_unchecked(-q_meas.into_inner());
        }
        let q_rel = q_prev.inverse() * q_meas;
        let angle = q_rel.angle();
        let raw_dx_r = angle / dt;
        let dx_r = self.prev_dx_r + a_d * (raw_dx_r - self.prev_dx_r);
        self.prev_dx_r = dx_r;

        let cutoff_r = self.cfg.min_cutoff + self.cfg.beta * dx_r;
        let a_r = alpha(cutoff_r, dt);
        let q_out = q_prev.slerp(&q_meas, a_r);
        let r_out = Rotation3::from(q_out);

        let filtered = Pose::new(r_out, t_out);
        self.prev_pose = Some(filtered);
        filtered
    }
}

#[inline]
fn alpha(cutoff_hz: f64, dt: f64) -> f64 {
    let tau = 1.0 / (2.0 * std::f64::consts::PI * cutoff_hz.max(1e-6));
    1.0 / (1.0 + tau / dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_one_euro_jitter_reduction_and_responsiveness() {
        let mut filter = OneEuroPoseFilter::new(OneEuroConfig::default());
        let dt = 1.0 / 30.0;
        let base_r = Rotation3::identity();
        let base_t = Vector3::new(0.0, 0.0, 1.0);

        // 1. Stationary noisy signal: variance should decrease significantly.
        let mut raw_var = 0.0;
        let mut filt_var = 0.0;
        for i in 0..60 {
            let jitter = if i % 2 == 0 { 0.01 } else { -0.01 };
            let m = Pose::new(base_r, base_t + Vector3::new(jitter, -jitter, jitter));
            let f = filter.filter(&m, dt);
            if i >= 10 {
                raw_var += (m.t - base_t).norm_squared();
                filt_var += (f.t - base_t).norm_squared();
            }
        }
        assert!(
            filt_var < raw_var * 0.25,
            "expected filter to reduce jitter variance: filt={filt_var} vs raw={raw_var}"
        );

        // 2. Step motion: filter should catch up rapidly (responsiveness).
        let target = Pose::new(
            Rotation3::from_euler_angles(0.0, 0.3, 0.0),
            Vector3::new(0.5, 0.0, 1.0),
        );
        let mut last = target;
        for _ in 0..20 {
            last = filter.filter(&target, dt);
        }
        assert!(
            last.translation_error(&target) < 0.05,
            "filter did not catch up to step motion: err={}",
            last.translation_error(&target)
        );
        assert!(
            last.rotation_error_deg(&target) < 2.0,
            "rotation did not catch up: err={} deg",
            last.rotation_error_deg(&target)
        );
    }
}
