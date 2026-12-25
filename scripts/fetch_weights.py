#!/usr/bin/env python3
"""Fetch and export LingBot-Vision ViT-S mixed-FP16 weights to SafeTensors.

Zero external Python dependencies (uses Python 3 standard library only).
Downloads the pinned PyTorch checkpoint from Hugging Face
(`robbyant/lingbot-vision-vit-small`), verifies its SHA-256 digest, bakes
`qkv.bias_mask` into `qkv.bias` (Q/V=1, K=0), validates `rope_embed.periods`,
converts Linear/Conv2d weights to IEEE-754 FP16 while keeping norms, biases,
tokens, LayerScale, and RoPE periods in FP32, and writes a SafeTensors file
compatible with `crates/lingbot-vit` (WebGPU F16, WebGPU F32, and WASM SIMD F32).

Usage:
    python3 scripts/fetch_weights.py
    python3 scripts/fetch_weights.py --output web/public/models/lingbot_vits_f16.safetensors
"""

from __future__ import annotations

import argparse
import array
import collections
import hashlib
import io
import json
import math
import os
import pickle
import struct
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

HF_REPO_ID = "robbyant/lingbot-vision-vit-small"
HF_REVISION = "127cbcec380de0bcd55bdc1b1fad3819850a6514"
HF_FILENAME = "model.pt"
HF_URL = f"https://huggingface.co/{HF_REPO_ID}/resolve/{HF_REVISION}/{HF_FILENAME}"
EXPECTED_PT_SHA256 = "dca36562cb6b0b34504df6edc18fa282c5ef06fb375c3e91d5487247a1096f9d"
EXPECTED_F16_SIZE = 43_363_544
EXPECTED_F16_SHA256 = "a8b252f0f7e2a6ae5458536ca7b72d76333c83807401ddf0f6da63ca48b5e7d8"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "web" / "public" / "models" / "lingbot_vits_f16.safetensors"


class _StorageRef:
    __slots__ = ("stype", "key", "location", "numel")

    def __init__(self, stype: str, key: str, location: str, numel: int) -> None:
        self.stype = stype
        self.key = key
        self.location = location
        self.numel = numel


class _TensorRef:
    __slots__ = ("storage", "offset", "size", "stride")

    def __init__(
        self,
        storage: _StorageRef,
        offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
    ) -> None:
        self.storage = storage
        self.offset = offset
        self.size = tuple(size)
        self.stride = tuple(stride)


def _rebuild_tensor_v2(
    storage: _StorageRef,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: object,
    metadata: object = None,
) -> _TensorRef:
    del requires_grad, backward_hooks, metadata
    return _TensorRef(storage, storage_offset, size, stride)


def _rebuild_from_type_v2(
    func: object,
    new_type: object,
    args: tuple[object, ...],
    state: object,
) -> object:
    del new_type, state
    assert callable(func)
    return func(*args)


class _SafeTorchUnpickler(pickle.Unpickler):
    """Restricted unpickler accepting only standard PyTorch state_dict primitives."""

    def find_class(self, module: str, name: str) -> object:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._tensor" and name == "_rebuild_from_type_v2":
            return _rebuild_from_type_v2
        if module == "torch" and (name.endswith("Storage") or name == "Tensor"):
            return name
        raise RuntimeError(f"Blocked unexpected pickle global: {module}.{name}")

    def persistent_load(self, saved_id: object) -> _StorageRef:
        if not isinstance(saved_id, tuple) or len(saved_id) != 5 or saved_id[0] != "storage":
            raise RuntimeError(f"Unexpected persistent_load payload: {saved_id!r}")
        _, stype, key, location, numel = saved_id
        return _StorageRef(str(stype), str(key), str(location), int(numel))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_pt(dest: Path, url: str = HF_URL) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pt.part")
    print(f"[fetch_weights] Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "mobile-cad-pose-weight-exporter/1.0"})
    t0 = time.perf_counter()
    h = hashlib.sha256()
    downloaded = 0
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        while chunk := resp.read(1024 * 1024):
            out.write(chunk)
            h.update(chunk)
            downloaded += len(chunk)
        if total and downloaded != total:
            raise RuntimeError(f"Truncated download: got {downloaded} bytes, expected {total}")
    digest = h.hexdigest()
    if digest != EXPECTED_PT_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: got {digest}, expected {EXPECTED_PT_SHA256}"
        )
    os.replace(tmp, dest)
    print(
        f"[fetch_weights] Downloaded {downloaded / 1e6:.2f} MB in {time.perf_counter() - t0:.1f}s "
        f"(sha256={digest[:12]}...)"
    )


def _is_contiguous(size: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    expected = 1
    for dim, st in zip(reversed(size), reversed(stride)):
        if dim != 1 and st != expected:
            return False
        expected *= dim
    return True


def _is_f16_weight(key: str, shape: tuple[int, ...]) -> bool:
    """Match `py_tools/export_vits.py`: cast only Linear & patch_embed Conv2d weights to F16."""
    if not key.endswith(".weight"):
        return False
    if len(shape) not in (2, 4):
        return False
    if "norm" in key:
        return False
    return True


def _read_f32_array(zf: zipfile.ZipFile, prefix: str, tensor: _TensorRef) -> array.array:
    if tensor.storage.stype != "FloatStorage":
        raise RuntimeError(f"Expected FloatStorage, got {tensor.storage.stype}")
    if tensor.offset != 0:
        raise RuntimeError(f"Unsupported non-zero storage_offset={tensor.offset}")
    if not _is_contiguous(tensor.size, tensor.stride):
        raise RuntimeError(f"Unsupported non-contiguous tensor size={tensor.size} stride={tensor.stride}")
    raw = zf.read(f"{prefix}data/{tensor.storage.key}")
    vals = array.array("f")
    vals.frombytes(raw)
    if sys.byteorder != "little":
        vals.byteswap()
    expected_numel = math.prod(tensor.size) if tensor.size else 1
    if len(vals) != expected_numel:
        raise RuntimeError(f"Storage length mismatch: got {len(vals)}, expected {expected_numel}")
    return vals


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> str:
    """Write a deterministic SafeTensors file and return its SHA-256 hex digest."""
    header: dict[str, object] = {
        "__metadata__": {
            "source_repo": HF_REPO_ID,
            "source_revision": HF_REVISION,
            "format": "mixed-f16",
        }
    }
    ordered_keys = sorted(tensors.keys())
    offset = 0
    for key in ordered_keys:
        dtype, shape, payload = tensors[key]
        end = offset + len(payload)
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    # Pad JSON header with spaces to 8-byte alignment per SafeTensors best practice.
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.part")
    h = hashlib.sha256()
    with tmp.open("wb") as out:
        len_prefix = struct.pack("<Q", len(header_bytes))
        out.write(len_prefix)
        h.update(len_prefix)
        out.write(header_bytes)
        h.update(header_bytes)
        for key in ordered_keys:
            _, _, payload = tensors[key]
            out.write(payload)
            h.update(payload)
    os.replace(tmp, path)
    return h.hexdigest()


def export_pt_to_safetensors(pt_path: Path, out_path: Path, *, f32_only: bool = False) -> str:
    t0 = time.perf_counter()
    with zipfile.ZipFile(pt_path, "r") as zf:
        pkl_entries = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_entries:
            raise RuntimeError(f"Invalid PyTorch archive (missing data.pkl): {pt_path}")
        pkl_name = pkl_entries[0]
        prefix = pkl_name[: -len("data.pkl")]
        byteorder_name = f"{prefix}byteorder"
        if byteorder_name in zf.namelist():
            byteorder = zf.read(byteorder_name).decode("ascii").strip()
            if byteorder != "little":
                raise RuntimeError(f"Unsupported checkpoint byteorder: {byteorder}")

        raw_obj = _SafeTorchUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if not isinstance(raw_obj, dict):
            raise RuntimeError(f"Unexpected checkpoint top-level type: {type(raw_obj)}")

        sd = raw_obj
        for wrapper in ("teacher", "model_state", "state_dict", "model", "backbone"):
            if wrapper in sd and isinstance(sd[wrapper], dict):
                sd = sd[wrapper]
                break

        # Strip optional `backbone.` prefix.
        cleaned: dict[str, _TensorRef] = {}
        for raw_k, v in sd.items():
            k = raw_k[len("backbone.") :] if raw_k.startswith("backbone.") else raw_k
            if not isinstance(v, _TensorRef):
                raise RuntimeError(f"Expected TensorRef for {k}, got {type(v)}")
            cleaned[k] = v

        # Validate rope_embed.periods formula: 100^(2 * arange(16) / 32).
        if "rope_embed.periods" not in cleaned:
            raise RuntimeError("Checkpoint missing rope_embed.periods")
        periods = _read_f32_array(zf, prefix, cleaned["rope_embed.periods"])
        if len(periods) != 16:
            raise RuntimeError(f"Unexpected rope_embed.periods len={len(periods)}")
        max_rope_diff = max(
            abs(periods[i] - (100.0 ** (2.0 * i / 32.0))) for i in range(16)
        )
        if max_rope_diff > 1e-5:
            raise RuntimeError(f"rope_embed.periods mismatch: max_diff={max_rope_diff:.3e}")

        out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
        bias_masks_checked = 0

        for k, tensor in cleaned.items():
            if k.endswith(".qkv.bias_mask"):
                mask = _read_f32_array(zf, prefix, tensor)
                if len(mask) != 1152:
                    raise RuntimeError(f"{k}: unexpected len {len(mask)}")
                if not (
                    all(v == 1.0 for v in mask[:384])
                    and all(v == 0.0 for v in mask[384:768])
                    and all(v == 1.0 for v in mask[768:])
                ):
                    raise RuntimeError(f"{k}: unexpected bias_mask pattern")
                bias_masks_checked += 1
                continue

            vals = _read_f32_array(zf, prefix, tensor)
            if k.endswith(".qkv.bias"):
                mask_key = k[: -len(".bias")] + ".bias_mask"
                if mask_key in cleaned:
                    mask = _read_f32_array(zf, prefix, cleaned[mask_key])
                    for i in range(len(vals)):
                        vals[i] *= mask[i]

            # Sanity-check for NaN/Inf.
            for v in vals:
                if not math.isfinite(v):
                    raise RuntimeError(f"Non-finite value detected in tensor {k}")

            if (not f32_only) and _is_f16_weight(k, tensor.size):
                payload = struct.pack(f"<{len(vals)}e", *vals)
                out_tensors[k] = ("F16", list(tensor.size), payload)
            else:
                if sys.byteorder != "little":
                    vals.byteswap()
                out_tensors[k] = ("F32", list(tensor.size), vals.tobytes())

        if bias_masks_checked != 12:
            raise RuntimeError(f"Expected 12 qkv.bias_mask tensors, found {bias_masks_checked}")

    digest = _write_safetensors(out_path, out_tensors)
    size_mb = out_path.stat().st_size / 1e6
    print(
        f"[fetch_weights] Exported {out_path} ({size_mb:.2f} MB, {len(out_tensors)} tensors) "
        f"in {time.perf_counter() - t0:.2f}s (sha256={digest})"
    )
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output SafeTensors path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--input-pt",
        type=Path,
        default=None,
        help="Optional local path to robbyant/lingbot-vision-vit-small model.pt",
    )
    parser.add_argument(
        "--f32",
        action="store_true",
        help="Export full FP32 instead of mixed FP16 (larger ~86 MB file).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate output even if it already exists.",
    )
    args = parser.parse_args()

    out_path: Path = args.output.resolve()
    if out_path.is_file() and not args.force:
        size = out_path.stat().st_size
        if (not args.f32 and size == EXPECTED_F16_SIZE) or (args.f32 and size > 80_000_000):
            print(
                f"[fetch_weights] Using existing weights: {out_path} "
                f"({size / 1e6:.2f} MB)"
            )
            return

    if args.input_pt is not None:
        pt_path = args.input_pt.resolve()
        if not pt_path.is_file():
            raise FileNotFoundError(pt_path)
        digest = _sha256_file(pt_path)
        if digest != EXPECTED_PT_SHA256:
            raise RuntimeError(
                f"SHA-256 mismatch for {pt_path}: got {digest}, expected {EXPECTED_PT_SHA256}"
            )
        export_pt_to_safetensors(pt_path, out_path, f32_only=args.f32)
        return

    with tempfile.TemporaryDirectory(prefix="lingbot_pt_") as tmpdir:
        pt_path = Path(tmpdir) / HF_FILENAME
        _download_pt(pt_path)
        export_pt_to_safetensors(pt_path, out_path, f32_only=args.f32)


if __name__ == "__main__":
    main()
