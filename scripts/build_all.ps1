# Build default model weights, unified WASM engine, and Vite frontend
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. "$PSScriptRoot\env.ps1"

Write-Host "[1/3] Ensuring LingBot-ViT-S mixed-F16 weights..." -ForegroundColor Cyan
Set-Location $root
python scripts/fetch_weights.py

Write-Host "[2/3] Building crates/web-engine -> web/src/wasm..." -ForegroundColor Cyan
wasm-pack build crates/web-engine --target web --release --out-dir ../../web/src/wasm

Write-Host "[3/3] Building web/ frontend..." -ForegroundColor Cyan
Set-Location "$root\web"
npm run build

Write-Host "Build complete!" -ForegroundColor Green
