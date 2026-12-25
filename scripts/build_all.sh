#!/usr/bin/env bash
# Build default model weights, unified WASM engine (+simd128), and Vite frontend.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/3] Ensuring LingBot-ViT-S mixed-F16 weights..."
python3 scripts/fetch_weights.py

echo "[2/3] Building crates/web-engine -> web/src/wasm..."
wasm-pack build crates/web-engine --target web --release --out-dir ../../web/src/wasm

echo "[3/3] Building web/ frontend..."
npm --prefix web run build

echo "Build complete!"
