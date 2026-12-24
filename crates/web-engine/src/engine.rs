//! `WebPoseEngine` WASM entry point combining LingBot-ViT (WebGPU),
//! coarse-to-fine template matching, LO-RANSAC + Huber GN PnP, and
//! real-time Lucas-Kanade optical flow tracking.

use std::sync::OnceLock;

use burn::prelude::{Device, Tensor};
use js_sys::Float32Array;
use lingbot_vit::{l2_normalize_patches, load_vit_from_safetensors, LingBotViTSmall, PrecisionMode};
use pose_tracker::{
    refine_pose_huber_gn, solve_pnp_lo_ransac, CameraIntrinsics, PnpConfig, Pose, PoseTracker,
    RefineConfig, TrackerConfig, TrackingState,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::matcher::{TemplateBank, EMBED_DIM, NUM_PATCHES};

const INPUT_SIZE: usize = 224;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const TOP_K_TEMPLATES: usize = 6;
const COS_MATCH_THRESHOLD: f32 = 0.30;
const MAX_TRACKER_POINTS: usize = 196;

static WGPU_READY: OnceLock<bool> = OnceLock::new();

#[derive(Serialize)]
struct RelocalizeResult {
    state: &'static str,
    r_gl: [f64; 9],
    t_gl: [f64; 3],
    r_cv: [f64; 9],
    t_cv: [f64; 3],
    inliers: usize,
    total_matches: usize,
    points_2d: Vec<f64>,
    vit_ms: f64,
    pnp_ms: f64,
}

#[derive(Serialize)]
struct TrackResult {
    state: &'static str,
    needs_reloc: bool,
    r_gl: [f64; 9],
    t_gl: [f64; 3],
    inliers: usize,
    inlier_ratio: f64,
    points_2d: Vec<f64>,
    track_ms: f64,
}

fn state_str(s: TrackingState) -> &'static str {
    match s {
        TrackingState::Init => "INIT",
        TrackingState::Tracking => "TRACKING",
        TrackingState::Lost => "LOST",
    }
}

fn pose_r_to_array(pose: &Pose) -> [f64; 9] {
    let m = pose.r.matrix();
    [
        m[(0, 0)], m[(0, 1)], m[(0, 2)],
        m[(1, 0)], m[(1, 1)], m[(1, 2)],
        m[(2, 0)], m[(2, 1)], m[(2, 2)],
    ]
}

fn pose_t_to_array(pose: &Pose) -> [f64; 3] {
    [pose.t.x, pose.t.y, pose.t.z]
}

/// Convert a CV-camera pose (`points3d` already in Three.js CAD object space)
/// into Three.js camera space: `R_gl = S * R_cv`, `t_gl = S * t_cv` where
/// `S = diag(1, -1, -1)`.
fn to_threejs_camera_only(pose: &Pose) -> Pose {
    let m = pose.r.matrix();
    let r_gl = nalgebra::Matrix3::new(
        m[(0, 0)], m[(0, 1)], m[(0, 2)],
        -m[(1, 0)], -m[(1, 1)], -m[(1, 2)],
        -m[(2, 0)], -m[(2, 1)], -m[(2, 2)],
    );
    let t_gl = nalgebra::Vector3::new(pose.t.x, -pose.t.y, -pose.t.z);
    Pose::new(nalgebra::Rotation3::from_matrix_unchecked(r_gl), t_gl)
}

fn now_ms() -> f64 {
    let global = js_sys::global();
    if let Some(perf) = js_sys::Reflect::get(&global, &JsValue::from_str("performance"))
        .ok()
        .and_then(|v| v.dyn_into::<web_sys::Performance>().ok())
    {
        return perf.now();
    }
    js_sys::Date::now()
}

/// Bilinearly crop & resize an RGBA ROI into an ImageNet-normalized CHW `[1, 3, 224, 224]` Vec.
fn crop_resize_normalize_rgba(
    rgba: &[u8],
    frame_w: usize,
    frame_h: usize,
    roi_x: f32,
    roi_y: f32,
    roi_size: f32,
) -> Vec<f32> {
    let plane = INPUT_SIZE * INPUT_SIZE;
    let mut out = vec![0.0f32; 3 * plane];
    let scale = roi_size / INPUT_SIZE as f32;
    let max_x = (frame_w.saturating_sub(1)) as f32;
    let max_y = (frame_h.saturating_sub(1)) as f32;

    for dy in 0..INPUT_SIZE {
        let sy = (roi_y + (dy as f32 + 0.5) * scale - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(frame_h.saturating_sub(1));
        let fy = sy - y0 as f32;
        let wy0 = 1.0 - fy;

        for dx in 0..INPUT_SIZE {
            let sx = (roi_x + (dx as f32 + 0.5) * scale - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(frame_w.saturating_sub(1));
            let fx = sx - x0 as f32;
            let wx0 = 1.0 - fx;

            let i00 = (y0 * frame_w + x0) * 4;
            let i01 = (y0 * frame_w + x1) * 4;
            let i10 = (y1 * frame_w + x0) * 4;
            let i11 = (y1 * frame_w + x1) * 4;

            let w00 = wx0 * wy0;
            let w01 = fx * wy0;
            let w10 = wx0 * fy;
            let w11 = fx * fy;

            let dst_idx = dy * INPUT_SIZE + dx;
            for c in 0..3 {
                let v = (rgba[i00 + c] as f32 * w00
                    + rgba[i01 + c] as f32 * w01
                    + rgba[i10 + c] as f32 * w10
                    + rgba[i11 + c] as f32 * w11)
                    * (1.0 / 255.0);
                out[c * plane + dst_idx] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    out
}

#[wasm_bindgen]
pub struct WebPoseEngine {
    device: Device,
    backend_kind: &'static str,
    fallback_note: String,
    supports_f16: bool,
    model: Option<LingBotViTSmall>,
    templates: TemplateBank,
    rgba_buffer: Vec<u8>,
    frame_width: u32,
    frame_height: u32,
    tracker: Option<PoseTracker>,
    last_inliers: usize,
    last_inlier_ratio: f64,
}

#[wasm_bindgen]
impl WebPoseEngine {
    /// Initialize WebGPU asynchronously, falling back to Burn Flex CPU (WASM SIMD)
    /// if WebGPU is unavailable.
    pub async fn init() -> Result<WebPoseEngine, JsValue> {
        console_error_panic_hook::set_once();

        let (device, backend_kind, supports_f16, fallback_note) =
            if let Some(&cached) = WGPU_READY.get() {
                (Device::default(), "webgpu", cached, String::new())
            } else {
                let wgpu_device = burn_wgpu::WgpuDevice::default();
                let opts = burn_wgpu::RuntimeOptions::with_tasks_max(Some(256))
                    .unwrap_or_default();
                match burn_wgpu::try_init_setup_async::<burn_wgpu::graphics::WebGpu>(
                    &wgpu_device,
                    opts,
                )
                .await
                {
                    Ok(setup) => {
                        let f16 = setup
                            .adapter
                            .features()
                            .contains(burn_wgpu::wgpu::Features::SHADER_F16);
                        let _ = WGPU_READY.set(f16);
                        (Device::default(), "webgpu", f16, String::new())
                    }
                    Err(e) => (
                        Device::flex(),
                        "wasm-simd",
                        false,
                        format!("WebGPU unavailable ({e:?}); using WASM SIMD CPU fallback"),
                    ),
                }
            };

        Ok(WebPoseEngine {
            device,
            backend_kind,
            fallback_note,
            supports_f16,
            model: None,
            templates: TemplateBank::new(),
            rgba_buffer: Vec::new(),
            frame_width: 0,
            frame_height: 0,
            tracker: None,
            last_inliers: 0,
            last_inlier_ratio: 0.0,
        })
    }

    /// Return the active backend name plus any fallback reason.
    pub fn backend_info(&self) -> String {
        if self.fallback_note.is_empty() {
            self.backend_kind.to_string()
        } else {
            format!("{} ({})", self.backend_kind, self.fallback_note)
        }
    }

    /// Load model weights from `.safetensors` bytes.
    /// Returns `"webgpu-f16"`, `"webgpu-f32"`, or `"wasm-simd-f32"`.
    pub fn load_weights(&mut self, data: &[u8], prefer_f16: bool) -> Result<String, JsValue> {
        let use_f16 = self.backend_kind == "webgpu" && prefer_f16 && self.supports_f16;
        let precision = if use_f16 {
            PrecisionMode::MixedF16
        } else {
            PrecisionMode::Fp32
        };

        let model = load_vit_from_safetensors(data, precision, &self.device)
            .map_err(|e| JsValue::from_str(&format!("load_weights failed: {e}")))?;
        self.model = Some(model);

        Ok(if self.backend_kind == "wasm-simd" {
            "wasm-simd-f32".to_string()
        } else if use_f16 {
            "webgpu-f16".to_string()
        } else {
            "webgpu-f32".to_string()
        })
    }

    /// Pre-allocate the single zero-copy RGBA input buffer for `width x height` frames.
    pub fn alloc_frame_buffer(&mut self, width: u32, height: u32) -> *mut u8 {
        let required = (width as usize) * (height as usize) * 4;
        if self.rgba_buffer.len() != required {
            self.rgba_buffer.resize(required, 0);
        }
        self.frame_width = width;
        self.frame_height = height;
        self.rgba_buffer.as_mut_ptr()
    }

    /// Pointer to the pre-allocated RGBA input buffer.
    pub fn rgba_buffer_ptr(&self) -> *mut u8 {
        self.rgba_buffer.as_ptr() as *mut u8
    }

    /// Extract L2-normalized `[196 * 384]` FP32 patch descriptors from a `224x224` RGBA ROI.
    pub async fn extract_template_patches(
        &mut self,
        roi_rgba: &[u8],
    ) -> Result<Float32Array, JsValue> {
        if roi_rgba.len() != INPUT_SIZE * INPUT_SIZE * 4 {
            return Err(JsValue::from_str("roi_rgba must be 224x224 RGBA"));
        }
        let input_chw = crop_resize_normalize_rgba(
            roi_rgba,
            INPUT_SIZE,
            INPUT_SIZE,
            0.0,
            0.0,
            INPUT_SIZE as f32,
        );
        let tokens = self.run_vit_async(input_chw, 1).await?;
        Ok(Float32Array::from(tokens.as_slice()))
    }

    /// Extract L2-normalized `[batch_size * 196 * 384]` FP32 patch descriptors from
    /// `batch_size` concatenated `224x224` RGBA ROIs in a single batched GPU pass.
    pub async fn extract_template_patches_batch(
        &mut self,
        batch_rgba: &[u8],
        batch_size: u32,
    ) -> Result<Float32Array, JsValue> {
        let b = batch_size as usize;
        let roi_bytes = INPUT_SIZE * INPUT_SIZE * 4;
        if b == 0 || batch_rgba.len() != b * roi_bytes {
            return Err(JsValue::from_str(
                "batch_rgba must be batch_size * 224 * 224 * 4 bytes",
            ));
        }
        let plane = INPUT_SIZE * INPUT_SIZE;
        let per_roi = 3 * plane;
        let mut input_chw = vec![0.0f32; b * per_roi];
        for i in 0..b {
            let src = &batch_rgba[i * roi_bytes..(i + 1) * roi_bytes];
            let dst = &mut input_chw[i * per_roi..(i + 1) * per_roi];
            for p in 0..plane {
                let s = p * 4;
                for c in 0..3 {
                    let v = src[s + c] as f32 * (1.0 / 255.0);
                    dst[c * plane + p] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                }
            }
        }
        let tokens = self.run_vit_async(input_chw, b).await?;
        Ok(Float32Array::from(tokens.as_slice()))
    }

    pub fn clear_templates(&mut self) {
        self.templates.clear();
    }

    pub fn add_template_view(&mut self, tokens: &[f32], points_3d: &[f32], num_valid: u32) {
        self.templates
            .add_view(tokens, points_3d, num_valid as usize);
    }

    /// Run ViT relocalization on the ROI inside the pre-allocated RGBA buffer,
    /// match against the template bank, solve LO-RANSAC + Huber GN PnP, and
    /// initialize the optical flow tracker.
    #[allow(clippy::too_many_arguments)]
    pub async fn relocalize_from_buffer(
        &mut self,
        roi_x: u32,
        roi_y: u32,
        roi_size: u32,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
    ) -> Result<JsValue, JsValue> {
        if self.frame_width == 0 || self.frame_height == 0 || self.rgba_buffer.is_empty() {
            return Err(JsValue::from_str("Frame buffer not allocated"));
        }
        if self.templates.is_empty() {
            return Err(JsValue::from_str("Template bank is empty"));
        }

        let t0 = now_ms();
        let input_chw = crop_resize_normalize_rgba(
            &self.rgba_buffer,
            self.frame_width as usize,
            self.frame_height as usize,
            roi_x as f32,
            roi_y as f32,
            roi_size as f32,
        );
        let query_tokens = self.run_vit_async(input_chw, 1).await?;
        let vit_ms = now_ms() - t0;

        let t1 = now_ms();
        let candidates = self.templates.match_query_top_k(
            &query_tokens,
            roi_x as f64,
            roi_y as f64,
            roi_size as f64,
            TOP_K_TEMPLATES,
            COS_MATCH_THRESHOLD,
        );

        let cam = CameraIntrinsics::new(
            fx as f64,
            fy as f64,
            cx as f64,
            cy as f64,
            self.frame_width,
            self.frame_height,
        );

        let pnp_config = PnpConfig {
            inlier_thresh_px: (roi_size as f64 / 14.0 * 0.75).clamp(6.0, 24.0),
            ..PnpConfig::default()
        };

        let mut best_candidate = None;
        let mut best_inliers = 0usize;
        let mut max_matches = 0usize;
        for (pts_3d, pts_2d) in candidates {
            if pts_3d.len() > max_matches {
                max_matches = pts_3d.len();
            }
            if pts_3d.len() >= 6 {
                if let Some(res) = solve_pnp_lo_ransac(&pts_3d, &pts_2d, &cam, &pnp_config) {
                    if best_candidate.is_none() || res.inlier_count > best_inliers {
                        best_inliers = res.inlier_count;
                        best_candidate = Some((res, pts_3d, pts_2d));
                    }
                }
            }
        }

        let result = if let Some((res, pts_3d, pts_2d)) = best_candidate {
            let total_matches = pts_3d.len();
            let refined = refine_pose_huber_gn(
                &res.pose,
                &pts_3d,
                &pts_2d,
                Some(&res.inlier_mask),
                &cam,
                &RefineConfig::default(),
            );
            let gl_pose = to_threejs_camera_only(&refined);

            let margin = 8.0;
            let max_u = cam.width as f64 - margin;
            let max_v = cam.height as f64 - margin;
            let mut inlier_3d = Vec::with_capacity(res.inlier_count);
            let mut inlier_2d = Vec::with_capacity(res.inlier_count);
            for (i, &is_inlier) in res.inlier_mask.iter().enumerate() {
                if is_inlier {
                    let p3 = pts_3d[i];
                    let p_cam = refined.transform_point(&p3);
                    if let Some(uv) = cam.project(&p_cam) {
                        if uv.x >= margin && uv.x <= max_u && uv.y >= margin && uv.y <= max_v {
                            inlier_3d.push(p3);
                            inlier_2d.push(uv);
                        }
                    }
                }
            }

            let tracker_cfg = TrackerConfig {
                pnp: PnpConfig {
                    inlier_thresh_px: 6.0,
                    ..Default::default()
                },
                min_inliers: 6,
                min_inlier_ratio: 0.25,
                ..Default::default()
            };
            let mut tracker = PoseTracker::new(cam, MAX_TRACKER_POINTS, tracker_cfg);
            tracker.initialize(&self.rgba_buffer, refined, &inlier_3d, &inlier_2d);
            self.last_inliers = tracker.last_inliers();
            self.last_inlier_ratio = tracker.last_inlier_ratio();
            self.tracker = Some(tracker);

            let mut flat_points_2d = Vec::with_capacity(inlier_2d.len() * 2);
            for uv in &inlier_2d {
                flat_points_2d.push(uv.x);
                flat_points_2d.push(uv.y);
            }

            RelocalizeResult {
                state: "TRACKING",
                r_gl: pose_r_to_array(&gl_pose),
                t_gl: pose_t_to_array(&gl_pose),
                r_cv: pose_r_to_array(&refined),
                t_cv: pose_t_to_array(&refined),
                inliers: res.inlier_count,
                total_matches,
                points_2d: flat_points_2d,
                vit_ms,
                pnp_ms: now_ms() - t1,
            }
        } else {
            self.last_inliers = 0;
            self.last_inlier_ratio = 0.0;
            let id = Pose::identity();
            RelocalizeResult {
                state: "LOST",
                r_gl: pose_r_to_array(&id),
                t_gl: pose_t_to_array(&id),
                r_cv: pose_r_to_array(&id),
                t_cv: pose_t_to_array(&id),
                inliers: 0,
                total_matches: max_matches,
                points_2d: Vec::new(),
                vit_ms,
                pnp_ms: now_ms() - t1,
            }
        };

        serde_wasm_bindgen::to_value(&result)
            .map_err(|e| JsValue::from_str(&format!("serialize error: {e}")))
    }

    /// Track the current frame in the pre-allocated RGBA buffer using optical flow + PnP.
    pub fn track_frame_from_buffer(
        &mut self,
        dt_sec: f32,
        _fx: f32,
        _fy: f32,
        _cx: f32,
        _cy: f32,
    ) -> JsValue {
        let t0 = now_ms();
        let res = if let Some(tracker) = self.tracker.as_mut() {
            let (state, pose_cv) = tracker.track_frame(&self.rgba_buffer, dt_sec as f64);
            self.last_inliers = tracker.last_inliers();
            self.last_inlier_ratio = tracker.last_inlier_ratio();
            let pose_gl = to_threejs_camera_only(&pose_cv);
            let needs_reloc = state != TrackingState::Tracking;
            let mut flat_points_2d = Vec::with_capacity(self.last_inliers * 2);
            if state == TrackingState::Tracking {
                for (uv, &is_inlier) in tracker.keypoints_2d().iter().zip(tracker.inlier_mask()) {
                    if is_inlier {
                        flat_points_2d.push(uv.x);
                        flat_points_2d.push(uv.y);
                    }
                }
            }
            TrackResult {
                state: state_str(state),
                needs_reloc,
                r_gl: pose_r_to_array(&pose_gl),
                t_gl: pose_t_to_array(&pose_gl),
                inliers: self.last_inliers,
                inlier_ratio: self.last_inlier_ratio,
                points_2d: flat_points_2d,
                track_ms: now_ms() - t0,
            }
        } else {
            let id = Pose::identity();
            TrackResult {
                state: "INIT",
                needs_reloc: true,
                r_gl: pose_r_to_array(&id),
                t_gl: pose_t_to_array(&id),
                inliers: 0,
                inlier_ratio: 0.0,
                points_2d: Vec::new(),
                track_ms: now_ms() - t0,
            }
        };

        serde_wasm_bindgen::to_value(&res).unwrap_or(JsValue::NULL)
    }
}

impl WebPoseEngine {
    async fn run_vit_async(
        &self,
        input_chw: Vec<f32>,
        batch_size: usize,
    ) -> Result<Vec<f32>, JsValue> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Model weights not loaded"))?;

        let input = Tensor::<1>::from_floats(input_chw.as_slice(), &self.device)
            .reshape([batch_size, 3, INPUT_SIZE, INPUT_SIZE]);

        let patches = l2_normalize_patches(model.forward_patch_tokens(input));
        let data = patches
            .into_data_async()
            .await
            .map_err(|e| JsValue::from_str(&format!("GPU readback failed: {e:?}")))?;
        let vec = data
            .try_to_vec::<f32>()
            .map_err(|e| JsValue::from_str(&format!("Tensor to_vec failed: {e:?}")))?;
        debug_assert_eq!(vec.len(), batch_size * NUM_PATCHES * EMBED_DIM);
        Ok(vec)
    }
}
