use burn::prelude::*;
use burn::tensor::DType;
use lingbot_vit::{load_vit_from_safetensors, PrecisionMode};
use std::path::Path;
use std::time::Instant;

fn load_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "file {} not multiple of 4 bytes", path.display());
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn mean_cosine_sim(a: &[f32], b: &[f32], dim: usize) -> f32 {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % dim, 0);
    let n = a.len() / dim;
    let mut sum_cos = 0.0f64;
    for i in 0..n {
        let sa = &a[i * dim..(i + 1) * dim];
        let sb = &b[i * dim..(i + 1) * dim];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in sa.iter().zip(sb.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
        sum_cos += dot / denom;
    }
    (sum_cos / n as f64) as f32
}

fn artifact_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("py_tools")
        .join("artifacts")
}

#[test]
fn verify_fp32_golden() {
    let device = Device::default();
    let root = artifact_root();
    let golden = root.join("golden");

    let weights_bytes = std::fs::read(root.join("lingbot_vits_f32.safetensors"))
        .expect("missing lingbot_vits_f32.safetensors");
    let model = load_vit_from_safetensors(&weights_bytes, PrecisionMode::Fp32, &device)
        .expect("failed to load FP32 model");

    let input_vec = load_f32_bin(&golden.join("input_224.bin"));
    let ref_q_rot = load_f32_bin(&golden.join("block0_q_rot.bin"));
    let ref_b0_out = load_f32_bin(&golden.join("block0_out.bin"));
    let ref_final = load_f32_bin(&golden.join("final_patch_tokens.bin"));

    let input = Tensor::<1>::from_floats(input_vec.as_slice(), &device)
        .reshape([1, 3, 224, 224])
        .cast(DType::F32);

    // Warmup
    let _ = model.forward_patch_tokens(input.clone()).to_data();

    let t0 = Instant::now();
    let (q_rot, b0_out, final_tokens) = model.forward_debug(input);
    let q_rot_vec: Vec<f32> = q_rot.to_data().try_to_vec().unwrap();
    let b0_out_vec: Vec<f32> = b0_out.to_data().try_to_vec().unwrap();
    let final_vec: Vec<f32> = final_tokens.to_data().try_to_vec().unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let diff_q_rot = max_abs_diff(&q_rot_vec, &ref_q_rot);
    let diff_b0_out = max_abs_diff(&b0_out_vec, &ref_b0_out);
    let diff_final = max_abs_diff(&final_vec, &ref_final);
    let cos_final = mean_cosine_sim(&final_vec, &ref_final, 384);

    println!("[FP32] block0_q_rot max_abs_diff       = {diff_q_rot:.6e} (limit < 1e-5)");
    println!("[FP32] block0_out max_abs_diff         = {diff_b0_out:.6e} (limit < 1e-4)");
    println!("[FP32] final_patch_tokens max_abs_diff = {diff_final:.6e} (limit < 1e-4)");
    println!("[FP32] final_patch_tokens mean_cos_sim = {cos_final:.6} (limit > 0.9999)");
    println!("[FP32] inference latency               = {elapsed_ms:.2} ms");

    assert!(diff_q_rot < 1e-5, "block0_q_rot diff too high: {diff_q_rot}");
    assert!(diff_b0_out < 1e-4, "block0_out diff too high: {diff_b0_out}");
    assert!(diff_final < 1e-4, "final_patch_tokens diff too high: {diff_final}");
    assert!(cos_final > 0.9999, "final_patch_tokens cos sim too low: {cos_final}");
}

#[test]
fn verify_mixed_f16_golden() {
    let device = Device::default();
    let root = artifact_root();
    let golden = root.join("golden");

    let weights_bytes = std::fs::read(root.join("lingbot_vits_f16.safetensors"))
        .expect("missing lingbot_vits_f16.safetensors");
    let model = load_vit_from_safetensors(&weights_bytes, PrecisionMode::MixedF16, &device)
        .expect("failed to load MixedF16 model");

    let input_vec = load_f32_bin(&golden.join("input_224.bin"));
    let ref_final = load_f32_bin(&golden.join("final_patch_tokens.bin"));

    let input = Tensor::<1>::from_floats(input_vec.as_slice(), &device)
        .reshape([1, 3, 224, 224])
        .cast(DType::F32);

    // Warmup
    let _ = model.forward_patch_tokens(input.clone()).to_data();

    let t0 = Instant::now();
    let final_tokens = model.forward_patch_tokens(input);
    let final_vec: Vec<f32> = final_tokens.to_data().try_to_vec().unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let diff_final = max_abs_diff(&final_vec, &ref_final);
    let cos_final = mean_cosine_sim(&final_vec, &ref_final, 384);

    println!("[MixedF16] final_patch_tokens max_abs_diff = {diff_final:.6e}");
    println!("[MixedF16] final_patch_tokens mean_cos_sim = {cos_final:.6} (limit > 0.995)");
    println!("[MixedF16] inference latency               = {elapsed_ms:.2} ms");

    assert!(cos_final > 0.995, "MixedF16 final_patch_tokens cos sim too low: {cos_final}");
}
