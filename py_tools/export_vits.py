"""Export LingBot-Vision ViT-S weights (F32 & mixed F16) and golden tensors.

Usage (from py_tools/):
    uv run python export_vits.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
VENDOR_DIR = SCRIPT_DIR / "vendor" / "lingbot-vision"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from lingbot_vision.loader import load_pretrained_backbone  # noqa: E402

ARTIFACTS_DIR = SCRIPT_DIR / "artifacts"
GOLDEN_DIR = ARTIFACTS_DIR / "golden"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_deterministic_input(size: int = 224, seed: int = 42) -> torch.Tensor:
    """Create a deterministic ImageNet-normalized [1, 3, H, W] FP32 tensor."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    r = 0.5 + 0.35 * np.sin(2.0 * np.pi * (2.0 * xx + 1.0 * yy)) + 0.1 * xx
    g = 0.5 + 0.35 * np.cos(2.0 * np.pi * (1.0 * xx - 3.0 * yy)) + 0.1 * yy
    b = 0.5 + 0.30 * np.sin(2.0 * np.pi * (3.0 * xx + 2.0 * yy)) - 0.1 * (xx - yy)
    noise = rng.normal(0.0, 0.02, size=(3, size, size)).astype(np.float32)
    img = np.clip(np.stack([r, g, b], axis=0) + noise, 0.0, 1.0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    norm = (img - mean) / std
    return torch.from_numpy(norm).unsqueeze(0).contiguous()


def save_golden_bin(name: str, tensor: torch.Tensor) -> dict:
    arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
    if arr.dtype != np.dtype("<f4"):
        arr = arr.astype("<f4")
    raw = arr.tobytes()
    out_path = GOLDEN_DIR / f"{name}.bin"
    out_path.write_bytes(raw)
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    return {
        "file": f"{name}.bin",
        "shape": list(arr.shape),
        "dtype": "float32",
        "endian": "little",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def is_f16_weight(key: str, tensor: torch.Tensor) -> bool:
    """Return True if tensor should be stored as F16 in the mixed-precision checkpoint.

    Only Linear and patch_embed Conv2d weights are cast to F16.
    ALL norms, biases, cls_token, storage_tokens, ls1.gamma, ls2.gamma,
    and rope_embed.periods remain in F32.
    """
    if not key.endswith(".weight"):
        return False
    if tensor.ndim not in (2, 4):
        return False
    if "norm" in key:
        return False
    return True


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Loading robbyant/lingbot-vision-vit-small in FP32 eval mode ===")
    model, embed_dim = load_pretrained_backbone(
        variant="small",
        device="cpu",
        dtype=torch.float32,
        verbose=True,
    )
    model.eval()
    print(f"embed_dim={embed_dim}")

    raw_sd = model.state_dict()
    print(f"\n=== Raw state_dict summary ({len(raw_sd)} tensors) ===")
    for k, v in raw_sd.items():
        print(f"  {k}: shape={list(v.shape)} dtype={v.dtype}")

    # Verify rope_embed.periods formula
    expected_periods = 100.0 ** (2.0 * torch.arange(16, dtype=torch.float32) / 32.0)
    actual_periods = raw_sd["rope_embed.periods"].detach().cpu().to(torch.float32)
    rope_max_diff = float((actual_periods - expected_periods).abs().max().item())
    print(f"\n[check] rope_embed.periods max abs diff vs 100^(2*arange(16)/32): {rope_max_diff:.3e}")
    if rope_max_diff > 1e-6:
        raise AssertionError(f"rope_embed.periods mismatch: max_diff={rope_max_diff}")

    # Process state_dict: strip backbone. prefix, verify & bake qkv.bias_mask
    f32_sd: dict[str, torch.Tensor] = {}
    f16_sd: dict[str, torch.Tensor] = {}
    bias_masks_checked = 0

    for raw_k, v in raw_sd.items():
        k = raw_k[len("backbone."):] if raw_k.startswith("backbone.") else raw_k
        if k.endswith(".qkv.bias_mask"):
            mask = v.detach().cpu().to(torch.float32)
            assert mask.shape == (1152,), f"Unexpected bias_mask shape: {mask.shape}"
            assert torch.all(mask[:384] == 1.0), f"{k}: Q mask not all 1"
            assert torch.all(mask[384:768] == 0.0), f"{k}: K mask not all 0"
            assert torch.all(mask[768:] == 1.0), f"{k}: V mask not all 1"
            bias_masks_checked += 1
            continue

        t_f32 = v.detach().cpu().to(torch.float32).contiguous()
        if k.endswith(".qkv.bias"):
            mask_key = raw_k[:-len(".bias")] + ".bias_mask"
            if mask_key in raw_sd:
                mask = raw_sd[mask_key].detach().cpu().to(torch.float32)
                t_f32 = (t_f32 * mask).contiguous()

        f32_sd[k] = t_f32
        if is_f16_weight(k, t_f32):
            f16_sd[k] = t_f32.to(torch.float16).contiguous()
        else:
            f16_sd[k] = t_f32

    print(f"[check] Verified and baked {bias_masks_checked} qkv.bias_mask tensors (Q/V=1, K=0)")

    # Save safetensors
    f32_path = ARTIFACTS_DIR / "lingbot_vits_f32.safetensors"
    f16_path = ARTIFACTS_DIR / "lingbot_vits_f16.safetensors"
    save_file(f32_sd, str(f32_path))
    save_file(f16_sd, str(f16_path))
    print(f"\nSaved {f32_path} ({f32_path.stat().st_size / 1e6:.2f} MB, {len(f32_sd)} tensors)")
    print(f"Saved {f16_path} ({f16_path.stat().st_size / 1e6:.2f} MB, {len(f16_sd)} tensors)")

    # Capture golden tensors
    inp = make_deterministic_input(size=224, seed=42)
    captured: dict[str, torch.Tensor] = {}

    orig_apply_rope = model.blocks[0].attn.apply_rope

    def hooked_apply_rope(q, k, rope):
        q_rot, k_rot = orig_apply_rope(q, k, rope)
        captured["block0_q_rot"] = q_rot.detach().cpu().clone()
        return q_rot, k_rot

    model.blocks[0].attn.apply_rope = hooked_apply_rope

    def block0_fwd_hook(_module, _args, output):
        out_t = output[0] if isinstance(output, (tuple, list)) else output
        captured["block0_out"] = out_t.detach().cpu().clone()

    handle = model.blocks[0].register_forward_hook(block0_fwd_hook)

    with torch.no_grad():
        out = model(inp, is_training=True)
        final_patch_tokens = out["x_norm_patchtokens"].detach().cpu()

    handle.remove()
    model.blocks[0].attn.apply_rope = orig_apply_rope

    assert "block0_q_rot" in captured, "Failed to capture block0_q_rot"
    assert "block0_out" in captured, "Failed to capture block0_out"

    print("\n=== Golden tensors ===")
    meta = {
        "model": "robbyant/lingbot-vision-vit-small",
        "embed_dim": embed_dim,
        "rope_max_diff": rope_max_diff,
        "bias_masks_checked": bias_masks_checked,
        "input_seed": 42,
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "tensors": {},
    }
    for name, tensor in [
        ("input_224", inp),
        ("block0_q_rot", captured["block0_q_rot"]),
        ("block0_out", captured["block0_out"]),
        ("final_patch_tokens", final_patch_tokens),
    ]:
        info = save_golden_bin(name, tensor)
        assert info["nan_count"] == 0 and info["inf_count"] == 0, f"{name} contains NaN/Inf!"
        meta["tensors"][name] = info
        print(
            f"  {name}: shape={info['shape']} bytes={info['bytes']} "
            f"min={info['min']:.4f} max={info['max']:.4f} "
            f"mean={info['mean']:.4f} std={info['std']:.4f} sha256={info['sha256'][:12]}..."
        )

    meta_path = GOLDEN_DIR / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved {meta_path}")
    print("Phase 1 export complete.")


if __name__ == "__main__":
    main()
