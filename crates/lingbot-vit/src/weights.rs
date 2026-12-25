use burn::prelude::*;
use burn::tensor::DType;
use half::f16;
use safetensors::SafeTensors;
use thiserror::Error;

use crate::model::{
    Attention, Block, LayerNormF32, LayerScaleF32, LinearLayer, LingBotViTSmall, Mlp, PatchEmbed,
    PrecisionMode, EMBED_DIM, MLP_DIM, NUM_BLOCKS, NUM_HEADS, QKV_DIM,
};
use crate::rope::precompute_rope_tables;

#[derive(Debug, Error)]
pub enum WeightError {
    #[error("safetensors parse error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("missing tensor `{0}`")]
    MissingTensor(String),
    #[error("unexpected dtype {got:?} for tensor `{name}`")]
    UnexpectedDtype {
        name: String,
        got: safetensors::Dtype,
    },
    #[error("unexpected shape {got:?} for tensor `{name}` (expected {expected:?})")]
    UnexpectedShape {
        name: String,
        got: Vec<usize>,
        expected: Vec<usize>,
    },
}

fn read_f32_vec(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, WeightError> {
    let view = st
        .tensor(name)
        .map_err(|_| WeightError::MissingTensor(name.to_string()))?;
    let data = view.data();
    match view.dtype() {
        safetensors::Dtype::F32 => {
            let out: Vec<f32> = data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok(out)
        }
        safetensors::Dtype::F16 => {
            let out: Vec<f32> = data
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect();
            Ok(out)
        }
        other => Err(WeightError::UnexpectedDtype {
            name: name.to_string(),
            got: other,
        }),
    }
}

fn check_shape(st: &SafeTensors<'_>, name: &str, expected: &[usize]) -> Result<(), WeightError> {
    let view = st
        .tensor(name)
        .map_err(|_| WeightError::MissingTensor(name.to_string()))?;
    if view.shape() != expected {
        return Err(WeightError::UnexpectedShape {
            name: name.to_string(),
            got: view.shape().to_vec(),
            expected: expected.to_vec(),
        });
    }
    Ok(())
}

/// Transpose a row-major `[out_features, in_features]` matrix to `[in_features, out_features]`.
fn transpose_2d(src: &[f32], out_features: usize, in_features: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; out_features * in_features];
    for o in 0..out_features {
        let row = &src[o * in_features..(o + 1) * in_features];
        for i in 0..in_features {
            dst[i * out_features + o] = row[i];
        }
    }
    dst
}

fn load_tensor_1d_f32(
    st: &SafeTensors<'_>,
    name: &str,
    len: usize,
    device: &Device,
) -> Result<Tensor<1>, WeightError> {
    check_shape(st, name, &[len])?;
    let data = read_f32_vec(st, name)?;
    Ok(Tensor::<1>::from_floats(data.as_slice(), device))
}

fn load_tensor_3d_f32(
    st: &SafeTensors<'_>,
    name: &str,
    shape: [usize; 3],
    device: &Device,
) -> Result<Tensor<3>, WeightError> {
    check_shape(st, name, &shape)?;
    let data = read_f32_vec(st, name)?;
    Ok(Tensor::<1>::from_floats(data.as_slice(), device).reshape(shape))
}

fn load_linear(
    st: &SafeTensors<'_>,
    weight_name: &str,
    bias_name: &str,
    out_features: usize,
    in_features: usize,
    precision: PrecisionMode,
    device: &Device,
) -> Result<LinearLayer, WeightError> {
    check_shape(st, weight_name, &[out_features, in_features])?;
    let w_f32 = read_f32_vec(st, weight_name)?;
    let w_t = transpose_2d(&w_f32, out_features, in_features);

    let weight_f32 = Tensor::<1>::from_floats(w_t.as_slice(), device)
        .reshape([1, in_features, out_features]);

    let weight = match precision {
        PrecisionMode::Fp32 => weight_f32,
        PrecisionMode::MixedF16 => weight_f32.cast(DType::F16),
    };

    let bias = load_tensor_1d_f32(st, bias_name, out_features, device)?.reshape([1, 1, out_features]);
    Ok(LinearLayer {
        weight,
        bias,
        precision,
    })
}

fn load_layernorm(
    st: &SafeTensors<'_>,
    prefix: &str,
    device: &Device,
) -> Result<LayerNormF32, WeightError> {
    let gamma = load_tensor_1d_f32(st, &format!("{prefix}.weight"), EMBED_DIM, device)?
        .reshape([1, 1, EMBED_DIM]);
    let beta = load_tensor_1d_f32(st, &format!("{prefix}.bias"), EMBED_DIM, device)?
        .reshape([1, 1, EMBED_DIM]);
    Ok(LayerNormF32 {
        gamma,
        beta,
        eps: 1e-5,
    })
}

fn load_layerscale(
    st: &SafeTensors<'_>,
    prefix: &str,
    device: &Device,
) -> Result<LayerScaleF32, WeightError> {
    let gamma = load_tensor_1d_f32(st, &format!("{prefix}.gamma"), EMBED_DIM, device)?
        .reshape([1, 1, EMBED_DIM]);
    Ok(LayerScaleF32 { gamma })
}

/// Load a `LingBotViTSmall` model from raw `.safetensors` bytes.
pub fn load_vit_from_safetensors(
    bytes: &[u8],
    precision: PrecisionMode,
    device: &Device,
) -> Result<LingBotViTSmall, WeightError> {
    let st = SafeTensors::deserialize(bytes)?;

    // Patch embed: [384, 3, 16, 16] -> flatten [384, 768] -> transpose [768, 384]
    let pe_w_name = "patch_embed.proj.weight";
    check_shape(&st, pe_w_name, &[EMBED_DIM, 3, 16, 16])?;
    let pe_w_f32 = read_f32_vec(&st, pe_w_name)?;
    let pe_w_t = transpose_2d(&pe_w_f32, EMBED_DIM, 3 * 16 * 16);
    let pe_weight_f32 = Tensor::<1>::from_floats(pe_w_t.as_slice(), device)
        .reshape([1, 3 * 16 * 16, EMBED_DIM]);
    let pe_weight = match precision {
        PrecisionMode::Fp32 => pe_weight_f32,
        PrecisionMode::MixedF16 => pe_weight_f32.cast(DType::F16),
    };
    let pe_bias = load_tensor_1d_f32(&st, "patch_embed.proj.bias", EMBED_DIM, device)?
        .reshape([1, 1, EMBED_DIM]);
    let patch_embed = PatchEmbed {
        proj: LinearLayer {
            weight: pe_weight,
            bias: pe_bias,
            precision,
        },
    };

    let cls_token = load_tensor_3d_f32(&st, "cls_token", [1, 1, EMBED_DIM], device)?;
    let storage_tokens = load_tensor_3d_f32(&st, "storage_tokens", [1, 4, EMBED_DIM], device)?;

    let periods = read_f32_vec(&st, "rope_embed.periods").ok();
    let rope = precompute_rope_tables(device, periods.as_deref());

    let mut blocks = Vec::with_capacity(NUM_BLOCKS);
    for i in 0..NUM_BLOCKS {
        let p = format!("blocks.{i}");
        let norm1 = load_layernorm(&st, &format!("{p}.norm1"), device)?;
        let attn = Attention {
            qkv: load_linear(
                &st,
                &format!("{p}.attn.qkv.weight"),
                &format!("{p}.attn.qkv.bias"),
                QKV_DIM,
                EMBED_DIM,
                precision,
                device,
            )?,
            proj: load_linear(
                &st,
                &format!("{p}.attn.proj.weight"),
                &format!("{p}.attn.proj.bias"),
                EMBED_DIM,
                EMBED_DIM,
                precision,
                device,
            )?,
            num_heads: NUM_HEADS,
        };
        let ls1 = load_layerscale(&st, &format!("{p}.ls1"), device)?;

        let norm2 = load_layernorm(&st, &format!("{p}.norm2"), device)?;
        let mlp = Mlp {
            fc1: load_linear(
                &st,
                &format!("{p}.mlp.fc1.weight"),
                &format!("{p}.mlp.fc1.bias"),
                MLP_DIM,
                EMBED_DIM,
                precision,
                device,
            )?,
            fc2: load_linear(
                &st,
                &format!("{p}.mlp.fc2.weight"),
                &format!("{p}.mlp.fc2.bias"),
                EMBED_DIM,
                MLP_DIM,
                precision,
                device,
            )?,
        };
        let ls2 = load_layerscale(&st, &format!("{p}.ls2"), device)?;

        blocks.push(Block {
            norm1,
            attn,
            ls1,
            norm2,
            mlp,
            ls2,
        });
    }

    let norm = load_layernorm(&st, "norm", device)?;

    Ok(LingBotViTSmall {
        patch_embed,
        cls_token,
        storage_tokens,
        rope,
        blocks,
        norm,
    })
}

#[cfg(all(test, feature = "flex-cpu"))]
mod tests {
    use super::*;
    use crate::model::l2_normalize_patches;
    use crate::rope::NUM_PATCHES;
    use std::path::Path;

    #[test]
    fn load_f16_safetensors_and_forward_flex_cpu() {
        let weights_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("web")
            .join("public")
            .join("models")
            .join("lingbot_vits_f16.safetensors");
        if !weights_path.is_file() {
            eprintln!(
                "Skipping test: {} not present (run `python3 scripts/fetch_weights.py`)",
                weights_path.display()
            );
            return;
        }

        let bytes = std::fs::read(&weights_path).expect("failed to read f16 safetensors");
        let device = Device::flex();
        let model = load_vit_from_safetensors(&bytes, PrecisionMode::Fp32, &device)
            .expect("failed to load lingbot_vits_f16.safetensors");

        let mut input_data = vec![0.0f32; 3 * 224 * 224];
        for (i, slot) in input_data.iter_mut().enumerate() {
            *slot = ((i % 97) as f32 / 97.0) * 2.0 - 1.0;
        }
        let input = Tensor::<1>::from_floats(input_data.as_slice(), &device)
            .reshape([1, 3, 224, 224]);
        let patches = l2_normalize_patches(model.forward_patch_tokens(input));
        assert_eq!(patches.dims(), [1, NUM_PATCHES, EMBED_DIM]);

        let vec: Vec<f32> = patches.to_data().try_to_vec().expect("to_vec failed");
        assert_eq!(vec.len(), NUM_PATCHES * EMBED_DIM);
        assert!(vec.iter().all(|v| v.is_finite()), "non-finite output detected");

        for p in 0..NUM_PATCHES {
            let norm: f32 = vec[p * EMBED_DIM..(p + 1) * EMBED_DIM]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-4,
                "patch {p} norm out of bounds: {norm}"
            );
        }

        // Verify patch 0 and patch 98 are not identical (non-degenerate features).
        let cos_0_98: f32 = vec[0..EMBED_DIM]
            .iter()
            .zip(&vec[98 * EMBED_DIM..99 * EMBED_DIM])
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            cos_0_98 < 0.999,
            "patch tokens appear degenerate (cos_0_98={cos_0_98})"
        );
    }
}
