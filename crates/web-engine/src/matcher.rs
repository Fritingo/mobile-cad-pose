//! Coarse-to-fine template matcher for 2D-3D CAD correspondences.
//!
//! Stores per-view L2-normalized valid patch tokens `[M_v, 384]`, corresponding
//! 3D CAD surface points `[M_v, 3]`, and a global view descriptor (the L2-normalized
//! mean of the view's patch tokens `[384]`).
//!
//! Matching pipeline:
//! 1. Rank all stored views by global cosine similarity and keep the top-K (K=3).
//! 2. For each top view, compute dense `[196, M_v]` cosine similarity between the
//!    query's 196 patch tokens (14x14 grid) and the template's `M_v` valid tokens.
//! 3. Apply mutual nearest-neighbor filtering + cosine similarity threshold.
//! 4. Back-map matched query patch indices to full-frame 2D `(u, v)` coordinates
//!    and return `(pts_3d, pts_2d)`.

use nalgebra::{Vector2, Vector3};

pub const EMBED_DIM: usize = 384;
pub const GRID_SIZE: usize = 14;
pub const NUM_PATCHES: usize = GRID_SIZE * GRID_SIZE; // 196
pub const PATCH_SIZE: usize = 16;
pub const INPUT_SIZE: f64 = 224.0;

/// Single rendered CAD template view.
pub struct TemplateView {
    /// L2-normalized valid patch descriptors, row-major `[num_valid, 384]`.
    pub tokens: Vec<f32>,
    /// Corresponding 3D CAD surface points, row-major `[num_valid, 3]`.
    pub points_3d: Vec<f32>,
    /// Number of valid foreground patches `M_v`.
    pub num_valid: usize,
    /// L2-normalized mean patch descriptor `[384]`.
    pub global_desc: [f32; EMBED_DIM],
}

/// Bank of rendered CAD template views (typically 42–64 views).
#[derive(Default)]
pub struct TemplateBank {
    views: Vec<TemplateView>,
}

impl TemplateBank {
    pub fn new() -> Self {
        Self { views: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.views.clear();
    }

    pub fn len(&self) -> usize {
        self.views.len()
    }

    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    /// Add a template view.
    /// `tokens` must have length `num_valid * 384` (L2-normalized).
    /// `points_3d` must have length `num_valid * 3`.
    pub fn add_view(&mut self, tokens: &[f32], points_3d: &[f32], num_valid: usize) {
        if num_valid == 0 {
            return;
        }
        assert_eq!(
            tokens.len(),
            num_valid * EMBED_DIM,
            "tokens length must be num_valid * 384"
        );
        assert_eq!(
            points_3d.len(),
            num_valid * 3,
            "points_3d length must be num_valid * 3"
        );

        let mut global_desc = [0.0f32; EMBED_DIM];
        for i in 0..num_valid {
            let row = &tokens[i * EMBED_DIM..(i + 1) * EMBED_DIM];
            for d in 0..EMBED_DIM {
                global_desc[d] += row[d];
            }
        }
        let norm_sq: f32 = global_desc.iter().map(|v| v * v).sum();
        if norm_sq > 1e-12 {
            let inv_norm = norm_sq.sqrt().recip();
            for v in &mut global_desc {
                *v *= inv_norm;
            }
        }

        self.views.push(TemplateView {
            tokens: tokens.to_vec(),
            points_3d: points_3d.to_vec(),
            num_valid,
            global_desc,
        });
    }

    /// Match 196 L2-normalized query patch tokens (`[196 * 384]`) against the template bank.
    ///
    /// Returns the best set of `(points_3d, points_2d)` from the top-`top_k` template views,
    /// with 2D points back-mapped from the `224x224` ROI crop to full-frame pixel coordinates.
    pub fn match_query(
        &self,
        query_tokens: &[f32],
        roi_x: f64,
        roi_y: f64,
        roi_size: f64,
        top_k: usize,
        cos_threshold: f32,
    ) -> (Vec<Vector3<f64>>, Vec<Vector2<f64>>) {
        self.match_query_top_k(query_tokens, roi_x, roi_y, roi_size, top_k, cos_threshold)
            .into_iter()
            .max_by_key(|(pts_3d, _)| pts_3d.len())
            .unwrap_or_else(|| (Vec::new(), Vec::new()))
    }

    /// Match 196 L2-normalized query patch tokens (`[196 * 384]`) against the template bank
    /// and return correspondences for each of the top-`top_k` template views.
    pub fn match_query_top_k(
        &self,
        query_tokens: &[f32],
        roi_x: f64,
        roi_y: f64,
        roi_size: f64,
        top_k: usize,
        cos_threshold: f32,
    ) -> Vec<(Vec<Vector3<f64>>, Vec<Vector2<f64>>)> {
        if self.views.is_empty() || query_tokens.len() != NUM_PATCHES * EMBED_DIM {
            return Vec::new();
        }

        // Compute L2-normalized global descriptor for the query.
        let mut q_global = [0.0f32; EMBED_DIM];
        for p in 0..NUM_PATCHES {
            let row = &query_tokens[p * EMBED_DIM..(p + 1) * EMBED_DIM];
            for d in 0..EMBED_DIM {
                q_global[d] += row[d];
            }
        }
        let q_norm_sq: f32 = q_global.iter().map(|v| v * v).sum();
        if q_norm_sq > 1e-12 {
            let inv = q_norm_sq.sqrt().recip();
            for v in &mut q_global {
                *v *= inv;
            }
        }

        // Rank views by global cosine similarity.
        let mut scores: Vec<(usize, f32)> = self
            .views
            .iter()
            .enumerate()
            .map(|(idx, v)| (idx, dot384(&q_global, &v.global_desc)))
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let k = top_k.min(scores.len());
        let scale = roi_size / INPUT_SIZE;
        let mut results = Vec::with_capacity(k);

        for &(view_idx, _) in &scores[..k] {
            let view = &self.views[view_idx];
            let m = view.num_valid;
            if m == 0 {
                continue;
            }

            // Dense similarity matrix [NUM_PATCHES, M]
            let mut best_t_for_q = vec![(0usize, -2.0f32); NUM_PATCHES];
            let mut second_t_for_q = vec![-2.0f32; NUM_PATCHES];
            let mut best_q_for_t = vec![(0usize, -2.0f32); m];

            for q in 0..NUM_PATCHES {
                let q_row = &query_tokens[q * EMBED_DIM..(q + 1) * EMBED_DIM];
                for t in 0..m {
                    let t_row = &view.tokens[t * EMBED_DIM..(t + 1) * EMBED_DIM];
                    let sim = dot384(q_row, t_row);
                    if sim > best_t_for_q[q].1 {
                        second_t_for_q[q] = best_t_for_q[q].1;
                        best_t_for_q[q] = (t, sim);
                    } else if sim > second_t_for_q[q] {
                        second_t_for_q[q] = sim;
                    }
                    if sim > best_q_for_t[t].1 {
                        best_q_for_t[t] = (q, sim);
                    }
                }
            }

            // Mutual nearest-neighbor + threshold
            let mut pts_3d = Vec::new();
            let mut pts_2d = Vec::new();
            for q in 0..NUM_PATCHES {
                let (t, sim) = best_t_for_q[q];
                if sim >= cos_threshold && best_q_for_t[t].0 == q {
                    let py = (q / GRID_SIZE) as f64;
                    let px = (q % GRID_SIZE) as f64;
                    // Center of patch in 224x224 ROI space -> full frame
                    let u = roi_x + (px * PATCH_SIZE as f64 + 8.0) * scale;
                    let v = roi_y + (py * PATCH_SIZE as f64 + 8.0) * scale;

                    let p3_base = t * 3;
                    pts_3d.push(Vector3::new(
                        view.points_3d[p3_base] as f64,
                        view.points_3d[p3_base + 1] as f64,
                        view.points_3d[p3_base + 2] as f64,
                    ));
                    pts_2d.push(Vector2::new(u, v));
                }
            }

            // Fallback: if mutual-NN yields < 8 matches, use top-1 forward NN with
            // Lowe ratio < 0.90 (in cosine distance space: (1 - s1) / (1 - s2)) & sim >= 0.35.
            if pts_3d.len() < 8 {
                pts_3d.clear();
                pts_2d.clear();
                for q in 0..NUM_PATCHES {
                    let (t, sim1) = best_t_for_q[q];
                    let sim2 = second_t_for_q[q];
                    let d1 = (1.0 - sim1).max(0.0);
                    let d2 = (1.0 - sim2).max(1e-6);
                    if sim1 >= 0.35 && (m < 2 || d1 < 0.90 * d2) {
                        let py = (q / GRID_SIZE) as f64;
                        let px = (q % GRID_SIZE) as f64;
                        let u = roi_x + (px * PATCH_SIZE as f64 + 8.0) * scale;
                        let v = roi_y + (py * PATCH_SIZE as f64 + 8.0) * scale;

                        let p3_base = t * 3;
                        pts_3d.push(Vector3::new(
                            view.points_3d[p3_base] as f64,
                            view.points_3d[p3_base + 1] as f64,
                            view.points_3d[p3_base + 2] as f64,
                        ));
                        pts_2d.push(Vector2::new(u, v));
                    }
                }
            }

            results.push((pts_3d, pts_2d));
        }

        results
    }
}

#[inline]
fn dot384(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..EMBED_DIM {
        sum += a[i] * b[i];
    }
    sum
}
