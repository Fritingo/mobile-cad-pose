use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::DType;

use crate::rope::{apply_rope, RopeTables, GRID_H, GRID_W, HEAD_DIM, NUM_PATCHES, NUM_PREFIX_TOKENS};

pub const EMBED_DIM: usize = 384;
pub const NUM_HEADS: usize = 6;
pub const QKV_DIM: usize = EMBED_DIM * 3; // 1152
pub const MLP_DIM: usize = EMBED_DIM * 4; // 1536
pub const NUM_BLOCKS: usize = 12;
pub const ATTN_SCALE: f32 = 0.125; // 1.0 / sqrt(64)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionMode {
    Fp32,
    MixedF16,
}

/// Linear layer storing weight as `[1, in_features, out_features]` and bias as `[1, 1, out_features]`.
/// In `MixedF16`, weight is stored in `DType::F16`, input is cast to F16 for the matmul,
/// and output is cast back to F32 before adding the FP32 bias.
#[derive(Clone, Debug)]
pub struct LinearLayer {
    pub weight: Tensor<3>,
    pub bias: Tensor<3>,
    pub precision: PrecisionMode,
}

impl LinearLayer {
    #[inline]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let out = match self.precision {
            PrecisionMode::Fp32 => x.matmul(self.weight.clone()),
            PrecisionMode::MixedF16 => {
                let x_f16 = x.cast(DType::F16);
                let y_f16 = x_f16.matmul(self.weight.clone());
                y_f16.cast(DType::F32)
            }
        };
        out + self.bias.clone()
    }
}

/// FP32 LayerNorm over the last dimension (`dim = 384`).
#[derive(Clone, Debug)]
pub struct LayerNormF32 {
    pub gamma: Tensor<3>,
    pub beta: Tensor<3>,
    pub eps: f32,
}

impl LayerNormF32 {
    #[inline]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mean = x.clone().mean_dim(2);
        let centered = x - mean;
        let var = centered.clone().powf_scalar(2.0).mean_dim(2);
        let inv_std = (var + self.eps).sqrt().recip();
        let norm = centered * inv_std;
        norm * self.gamma.clone() + self.beta.clone()
    }
}

/// FP32 LayerScale: `x * gamma`.
#[derive(Clone, Debug)]
pub struct LayerScaleF32 {
    pub gamma: Tensor<3>,
}

impl LayerScaleF32 {
    #[inline]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        x * self.gamma.clone()
    }
}

/// Pure reshape/permute Patch Embedding:
/// `[B, 3, 224, 224] -> [B, 3, 14, 16, 14, 16] -> permute([0, 2, 4, 1, 3, 5]) -> [B, 196, 768] -> Linear(768, 384)`.
#[derive(Clone, Debug)]
pub struct PatchEmbed {
    pub proj: LinearLayer,
}

impl PatchEmbed {
    pub fn forward(&self, x: Tensor<4>) -> Tensor<3> {
        let [b, c, h, w] = x.dims();
        debug_assert_eq!(c, 3);
        debug_assert_eq!(h, GRID_H * 16);
        debug_assert_eq!(w, GRID_W * 16);

        let patches = x
            .reshape([b, c, GRID_H, 16, GRID_W, 16])
            .permute([0, 2, 4, 1, 3, 5])
            .reshape([b, NUM_PATCHES, c * 16 * 16]);
        self.proj.forward(patches)
    }
}

/// Explicit Multi-Head Self-Attention with 2D RoPE and FP32 Softmax.
#[derive(Clone, Debug)]
pub struct Attention {
    pub qkv: LinearLayer,
    pub proj: LinearLayer,
    pub num_heads: usize,
}

impl Attention {
    /// Returns `(out, q_rot)`.
    pub fn forward(&self, x: Tensor<3>, rope: &RopeTables) -> (Tensor<3>, Tensor<4>) {
        let [b, n, c] = x.dims();
        let qkv = self
            .qkv
            .forward(x)
            .reshape([b, n, 3, self.num_heads, HEAD_DIM])
            .permute([2, 0, 3, 1, 4]); // [3, B, 6, N, 64]

        let q = qkv
            .clone()
            .slice([0..1, 0..b, 0..self.num_heads, 0..n, 0..HEAD_DIM])
            .squeeze_dim::<4>(0);
        let k = qkv
            .clone()
            .slice([1..2, 0..b, 0..self.num_heads, 0..n, 0..HEAD_DIM])
            .squeeze_dim::<4>(0);
        let v = qkv
            .slice([2..3, 0..b, 0..self.num_heads, 0..n, 0..HEAD_DIM])
            .squeeze_dim::<4>(0);

        let (q_rot, k_rot) = apply_rope(q, k, &rope.sin, &rope.cos);

        // Explicit Q @ K^T * 0.125 -> f32 Softmax -> @ V
        let scores = q_rot.clone().matmul(k_rot.swap_dims(2, 3)) * ATTN_SCALE;
        let attn = softmax(scores, 3);
        let out = attn.matmul(v).swap_dims(1, 2).reshape([b, n, c]);

        (self.proj.forward(out), q_rot)
    }
}

/// Transformer MLP with exact GELU (erf, non-approx).
#[derive(Clone, Debug)]
pub struct Mlp {
    pub fc1: LinearLayer,
    pub fc2: LinearLayer,
}

impl Mlp {
    #[inline]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = gelu(self.fc1.forward(x));
        self.fc2.forward(h)
    }
}

/// Single ViT Transformer Block with pre-LayerNorm and LayerScale.
#[derive(Clone, Debug)]
pub struct Block {
    pub norm1: LayerNormF32,
    pub attn: Attention,
    pub ls1: LayerScaleF32,
    pub norm2: LayerNormF32,
    pub mlp: Mlp,
    pub ls2: LayerScaleF32,
}

impl Block {
    pub fn forward(&self, x: Tensor<3>, rope: &RopeTables) -> (Tensor<3>, Tensor<4>) {
        let (attn_out, q_rot) = self.attn.forward(self.norm1.forward(x.clone()), rope);
        let x = x + self.ls1.forward(attn_out);
        let mlp_out = self.mlp.forward(self.norm2.forward(x.clone()));
        let x = x + self.ls2.forward(mlp_out);
        (x, q_rot)
    }
}

/// LingBot-Vision ViT-Small (12 blocks, dim=384, heads=6, patch=16x16).
#[derive(Clone, Debug)]
pub struct LingBotViTSmall {
    pub patch_embed: PatchEmbed,
    pub cls_token: Tensor<3>,
    pub storage_tokens: Tensor<3>,
    pub rope: RopeTables,
    pub blocks: Vec<Block>,
    pub norm: LayerNormF32,
}

impl LingBotViTSmall {
    fn prepare_tokens(&self, x: Tensor<4>) -> Tensor<3> {
        let [b, _, _, _] = x.dims();
        let patches = self.patch_embed.forward(x);
        let cls = self.cls_token.clone().expand([b, 1, EMBED_DIM]);
        let storage = self.storage_tokens.clone().expand([b, 4, EMBED_DIM]);
        Tensor::cat(vec![cls, storage, patches], 1)
    }

    /// Forward pass returning only the 196 normalized patch tokens `[B, 196, 384]`.
    pub fn forward_patch_tokens(&self, x: Tensor<4>) -> Tensor<3> {
        let mut h = self.prepare_tokens(x);
        for block in &self.blocks {
            let (next, _) = block.forward(h, &self.rope);
            h = next;
        }
        let [b, s, d] = h.dims();
        let h_norm = self.norm.forward(h);
        h_norm.slice([0..b, NUM_PREFIX_TOKENS..s, 0..d])
    }

    /// Debug forward pass returning `(block0_q_rot, block0_out, final_patch_tokens)`.
    pub fn forward_debug(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<3>, Tensor<3>) {
        let mut h = self.prepare_tokens(x);
        let mut block0_q_rot = None;
        let mut block0_out = None;

        for (idx, block) in self.blocks.iter().enumerate() {
            let (next, q_rot) = block.forward(h, &self.rope);
            if idx == 0 {
                block0_q_rot = Some(q_rot);
                block0_out = Some(next.clone());
            }
            h = next;
        }

        let [b, s, d] = h.dims();
        let h_norm = self.norm.forward(h);
        let final_patch_tokens = h_norm.slice([0..b, NUM_PREFIX_TOKENS..s, 0..d]);

        (
            block0_q_rot.expect("model must have at least 1 block"),
            block0_out.expect("model must have at least 1 block"),
            final_patch_tokens,
        )
    }
}

/// L2-normalize patch tokens along the last (embedding) dimension.
pub fn l2_normalize_patches(tokens: Tensor<3>) -> Tensor<3> {
    let norm = (tokens.clone().powf_scalar(2.0).sum_dim(2) + 1e-12).sqrt();
    tokens / norm
}
