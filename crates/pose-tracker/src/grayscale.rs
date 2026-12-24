//! Zero-copy RGBA -> Grayscale conversion with optional WASM `simd128` acceleration.
//!
//! Uses integer BT.601 luma approximation:
//! ```text
//! luma = ((77 * R + 150 * G + 29 * B) >> 8)
//! ```
//! Writes directly into a caller-supplied, pre-allocated `&mut [u8]` buffer to avoid
//! per-frame heap allocations.

/// Converts an RGBA8 pixel buffer (`4 * N` bytes) into grayscale (`N` bytes) in-place
/// into `out`. Panics if `rgba.len() != out.len() * 4`.
pub fn rgba_to_gray(rgba: &[u8], out: &mut [u8]) {
    assert_eq!(
        rgba.len(),
        out.len() * 4,
        "rgba buffer must be exactly 4x the length of grayscale output buffer"
    );

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        rgba_to_gray_simd128(rgba, out);
        return;
    }

    #[allow(unreachable_code)]
    rgba_to_gray_scalar(rgba, out);
}

/// Scalar integer BT.601 RGBA -> Grayscale fallback (also used for SIMD tail).
#[inline]
pub fn rgba_to_gray_scalar(rgba: &[u8], out: &mut [u8]) {
    for (dst, px) in out.iter_mut().zip(rgba.chunks_exact(4)) {
        let r = px[0] as u32;
        let g = px[1] as u32;
        let b = px[2] as u32;
        *dst = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
    }
}

/// WASM SIMD128 RGBA -> Grayscale inner loop (processes 4 RGBA pixels per iteration).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn rgba_to_gray_simd128(rgba: &[u8], out: &mut [u8]) {
    use core::arch::wasm32::*;

    let chunks = out.len() / 4;
    let w_r = u32x4_splat(77);
    let w_g = u32x4_splat(150);
    let w_b = u32x4_splat(29);
    let mask_ff = u32x4_splat(0xFF);

    for i in 0..chunks {
        let base = i * 16;
        // Load 4 packed RGBA pixels (little-endian: 0xAABBGGRR per u32 lane).
        let v = unsafe { v128_load(rgba.as_ptr().add(base) as *const v128) };
        let r = v128_and(v, mask_ff);
        let g = v128_and(u32x4_shr(v, 8), mask_ff);
        let b = v128_and(u32x4_shr(v, 16), mask_ff);

        let sum = u32x4_add(
            u32x4_add(u32x4_mul(r, w_r), u32x4_mul(g, w_g)),
            u32x4_mul(b, w_b),
        );
        let luma = u32x4_shr(sum, 8);

        let o = i * 4;
        out[o] = u32x4_extract_lane::<0>(luma) as u8;
        out[o + 1] = u32x4_extract_lane::<1>(luma) as u8;
        out[o + 2] = u32x4_extract_lane::<2>(luma) as u8;
        out[o + 3] = u32x4_extract_lane::<3>(luma) as u8;
    }

    let rem_start = chunks * 4;
    if rem_start < out.len() {
        rgba_to_gray_scalar(&rgba[rem_start * 4..], &mut out[rem_start..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rgba_to_gray_parity() {
        // Test 19 pixels (4 full SIMD chunks + 3 scalar tail pixels).
        let n = 19usize;
        let mut rgba = vec![0u8; n * 4];
        for i in 0..n {
            rgba[i * 4] = ((i * 37) % 256) as u8;
            rgba[i * 4 + 1] = ((i * 73 + 11) % 256) as u8;
            rgba[i * 4 + 2] = ((i * 19 + 200) % 256) as u8;
            rgba[i * 4 + 3] = 255;
        }
        let mut out_main = vec![0u8; n];
        let mut out_scalar = vec![0u8; n];
        rgba_to_gray(&rgba, &mut out_main);
        rgba_to_gray_scalar(&rgba, &mut out_scalar);
        assert_eq!(out_main, out_scalar);

        // Spot-check pure white -> (77+150+29)*255 >> 8 = 256*255 >> 8 = 255.
        let white = [255u8, 255, 255, 255];
        let mut w_out = [0u8; 1];
        rgba_to_gray(&white, &mut w_out);
        assert_eq!(w_out[0], 255);
    }
}
