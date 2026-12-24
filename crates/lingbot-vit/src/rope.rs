use burn::prelude::*;
use burn::tensor::DType;
use std::f32::consts::PI;

pub const ROPE_BASE: f32 = 100.0;
pub const GRID_H: usize = 14;
pub const GRID_W: usize = 14;
pub const NUM_PATCHES: usize = GRID_H * GRID_W; // 196
pub const NUM_PREFIX_TOKENS: usize = 5; // 1 CLS + 4 storage
pub const TOTAL_TOKENS: usize = NUM_PREFIX_TOKENS + NUM_PATCHES; // 201
pub const HEAD_DIM: usize = 64;
pub const HALF_HEAD_DIM: usize = HEAD_DIM / 2; // 32
pub const PERIODS_LEN: usize = HEAD_DIM / 4; // 16

/// Precomputed FP32 cosine and sine tables for 2D RoPE.
/// Shapes: `[1, 1, 196, 64]`.
#[derive(Clone, Debug)]
pub struct RopeTables {
    pub cos: Tensor<4>,
    pub sin: Tensor<4>,
}

/// Precompute static FP32 RoPE cos/sin tables `[1, 1, 196, 64]` using the
/// LingBot-Vision formula:
/// - `base = 100.0`
/// - `normalize_coords = "separate"` (centered in `[-1, 1]`)
/// - `periods = base^(2 * arange(16) / 32)` (length 16)
/// - `y` before `x`: `[y0..15, x0..15]` tiled to 64 (`[y, x, y, x]`)
pub fn precompute_rope_tables(device: &Device, periods_override: Option<&[f32]>) -> RopeTables {
    let mut periods = [0.0f32; PERIODS_LEN];
    if let Some(p) = periods_override {
        assert_eq!(
            p.len(),
            PERIODS_LEN,
            "rope_embed.periods must have length {PERIODS_LEN}, got {}",
            p.len()
        );
        periods.copy_from_slice(p);
    } else {
        for i in 0..PERIODS_LEN {
            let exp = (2 * i) as f32 / (HALF_HEAD_DIM as f32);
            periods[i] = ROPE_BASE.powf(exp);
        }
    }

    let mut cos_data = Vec::with_capacity(NUM_PATCHES * HEAD_DIM);
    let mut sin_data = Vec::with_capacity(NUM_PATCHES * HEAD_DIM);

    for iy in 0..GRID_H {
        let y_norm = ((iy as f32) + 0.5) / (GRID_H as f32) * 2.0 - 1.0;
        for ix in 0..GRID_W {
            let x_norm = ((ix as f32) + 0.5) / (GRID_W as f32) * 2.0 - 1.0;

            let mut angles_32 = [0.0f32; HALF_HEAD_DIM];
            for k in 0..PERIODS_LEN {
                angles_32[k] = 2.0 * PI * y_norm / periods[k];
                angles_32[PERIODS_LEN + k] = 2.0 * PI * x_norm / periods[k];
            }

            // Tile [y0..15, x0..15] to 64: [y, x, y, x]
            for &a in &angles_32 {
                cos_data.push(a.cos());
                sin_data.push(a.sin());
            }
            for &a in &angles_32 {
                cos_data.push(a.cos());
                sin_data.push(a.sin());
            }
        }
    }

    let cos = Tensor::<1>::from_floats(cos_data.as_slice(), device)
        .reshape([1, 1, NUM_PATCHES, HEAD_DIM])
        .cast(DType::F32);
    let sin = Tensor::<1>::from_floats(sin_data.as_slice(), device)
        .reshape([1, 1, NUM_PATCHES, HEAD_DIM])
        .cast(DType::F32);

    RopeTables { cos, sin }
}

/// Split-half rotate: `cat([-x2, x1], dim=-1)`.
#[inline]
fn rope_rotate_half(x: Tensor<4>) -> Tensor<4> {
    let [b, h, s, d] = x.dims();
    let half = d / 2;
    let x1 = x.clone().slice([0..b, 0..h, 0..s, 0..half]);
    let x2 = x.slice([0..b, 0..h, 0..s, half..d]);
    Tensor::cat(vec![x2.neg(), x1], 3)
}

/// Apply 2D RoPE strictly in FP32 to spatial tokens `[5..201]` of `q` and `k`,
/// leaving prefix tokens `[0..5]` (1 CLS + 4 storage) unchanged.
///
/// Shapes:
/// - `q`, `k`: `[B, 6, 201, 64]`
/// - `sin`, `cos`: `[1, 1, 196, 64]`
pub fn apply_rope(
    q: Tensor<4>,
    k: Tensor<4>,
    sin: &Tensor<4>,
    cos: &Tensor<4>,
) -> (Tensor<4>, Tensor<4>) {
    let q_f32 = q.cast(DType::F32);
    let k_f32 = k.cast(DType::F32);

    let [b, h, s, d] = q_f32.dims();
    debug_assert_eq!(s, TOTAL_TOKENS, "expected 201 tokens, got {s}");
    debug_assert_eq!(d, HEAD_DIM, "expected head_dim 64, got {d}");

    let q_prefix = q_f32
        .clone()
        .slice([0..b, 0..h, 0..NUM_PREFIX_TOKENS, 0..d]);
    let q_patch = q_f32.slice([0..b, 0..h, NUM_PREFIX_TOKENS..s, 0..d]);

    let k_prefix = k_f32
        .clone()
        .slice([0..b, 0..h, 0..NUM_PREFIX_TOKENS, 0..d]);
    let k_patch = k_f32.slice([0..b, 0..h, NUM_PREFIX_TOKENS..s, 0..d]);

    let q_rot_patch =
        q_patch.clone() * cos.clone() + rope_rotate_half(q_patch) * sin.clone();
    let k_rot_patch =
        k_patch.clone() * cos.clone() + rope_rotate_half(k_patch) * sin.clone();

    let q_out = Tensor::cat(vec![q_prefix, q_rot_patch], 2);
    let k_out = Tensor::cat(vec![k_prefix, k_rot_patch], 2);

    (q_out, k_out)
}
