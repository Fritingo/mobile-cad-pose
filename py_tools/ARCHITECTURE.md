# LingBot-Vision ViT-S Architecture & Export Notes

## Model Config (`lbot_vision_vits.yaml`)
- **Architecture**: `vit_small` (12 transformer blocks, `embed_dim = 384`, `num_heads = 6`, `head_dim = 64`)
- **Patch size**: `16x16` (`patch_embed.proj`: Conv2d `3 -> 384`, kernel `16`, stride `16`)
- **Tokens at 224x224**: `1` CLS token + `4` storage (register) tokens + `14 * 14 = 196` patch tokens = `201` total tokens
- **Norm layer**: `layernormbf16` (LayerNorm, `eps = 1e-5`, exported in FP32)
- **FFN**: `mlp` (`384 -> 1536 -> 384`, GELU, with biases)
- **LayerScale**: `ls1.gamma`, `ls2.gamma` (initialized `1e-5`, exported in FP32)
- **QKV bias masking**: `mask_k_bias: true` — `qkv.bias_mask` is `1.0` on Q `[0:384]` and V `[768:1152]`, and `0.0` on K `[384:768]`. During export, `qkv.bias` is pre-baked as `qkv.bias * qkv.bias_mask` and `qkv.bias_mask` is omitted from `.safetensors`.

## Key Mapping (`.safetensors`)
- Any leading `"backbone."` prefix is stripped.
- `patch_embed.proj.weight`: `[384, 3, 16, 16]` (F32 in `lingbot_vits_f32.safetensors`, F16 in `lingbot_vits_f16.safetensors`)
- `patch_embed.proj.bias`: `[384]` (F32 in both)
- `cls_token`: `[1, 1, 384]` (F32 in both)
- `storage_tokens`: `[1, 4, 384]` (F32 in both)
- `rope_embed.periods`: `[16]` (F32 in both)
- `blocks.{i}.attn.qkv.weight`: `[1152, 384]` (F32 / F16)
- `blocks.{i}.attn.qkv.bias`: `[1152]` (F32, K slice zeroed)
- `blocks.{i}.attn.proj.weight`: `[384, 384]` (F32 / F16)
- `blocks.{i}.attn.proj.bias`: `[384]` (F32)
- `blocks.{i}.mlp.fc1.weight`: `[1536, 384]` (F32 / F16)
- `blocks.{i}.mlp.fc1.bias`: `[1536]` (F32)
- `blocks.{i}.mlp.fc2.weight`: `[384, 1536]` (F32 / F16)
- `blocks.{i}.mlp.fc2.bias`: `[384]` (F32)
- `blocks.{i}.norm1.{weight,bias}`, `blocks.{i}.norm2.{weight,bias}`: `[384]` (F32)
- `blocks.{i}.ls1.gamma`, `blocks.{i}.ls2.gamma`: `[384]` (F32)
- `norm.{weight,bias}`: `[384]` (F32)

## 2D RoPE Formula
- `pos_embed_rope_base = 100.0`
- `pos_embed_rope_normalize_coords = "separate"`
- `pos_embed_rope_rescale_coords = 2`
- `pos_embed_rope_dtype = "fp32"`
- `rope_embed.periods = 100^(2 * arange(16) / 32)` (length 16 = `head_dim // 4`).
- For patch grid `(H, W)` (e.g., `14 x 14`), eval normalized coords are centered in `[-1, 1]` (`rescale_coords = 2` is training-only).
- Angles for each coordinate axis `(y, x)` are `2 * pi * coords / periods`, tiled across the 64-dim head (`[y_angles, x_angles, y_angles, x_angles]`).
- `apply_rope` applies `rotate_half` to the patch tokens only (`q[:, :, 5:, :]` and `k[:, :, 5:, :]`); CLS + 4 storage tokens (`[:, :, :5, :]`) are left unrotated.

## Coordinate Conventions
- **OpenCV / Computer Vision camera frame**: `+X` right, `+Y` down, `+Z` forward (into the scene).
- **Three.js / WebGL camera frame**: `+X` right, `+Y` up, `-Z` forward (camera looks along `-Z`).
- Conversion between OpenCV and Three.js is a `180°` rotation about the X-axis: `diag(1, -1, -1)`.
