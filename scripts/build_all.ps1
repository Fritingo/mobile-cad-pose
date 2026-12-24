# Build unified WASM engine and Vite frontend
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. "$PSScriptRoot\env.ps1"

Write-Host "[1/2] Building crates/web-engine -> web/src/wasm..." -ForegroundColor Cyan
Set-Location $root
wasm-pack build crates/web-engine --target web --release --out-dir ../../web/src/wasm

Write-Host "[2/2] Building web/ frontend..." -ForegroundColor Cyan
Set-Location "$root\web"
npm run build

Write-Host "Build complete!" -ForegroundColor Green
