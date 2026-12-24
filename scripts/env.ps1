# Prepend newly installed toolchain paths to $env:PATH for fresh shells.
$uvDir = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe"
$cargoBin = "$env:USERPROFILE\.cargo\bin"
$nodeDir = "$env:LOCALAPPDATA\Programs\node"
$gitBin = "$env:LOCALAPPDATA\Programs\mingit\cmd"
$rustLldDir = "$env:USERPROFILE\.rustup\toolchains\stable-x86_64-pc-windows-gnu\lib\rustlib\x86_64-pc-windows-gnu\bin\gcc-ld"

$winlibsPkg = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Directory -Filter "BrechtSanders.WinLibs*" -ErrorAction SilentlyContinue | Select-Object -First 1
$extra = @($cargoBin, $uvDir, $nodeDir, $gitBin, $rustLldDir)
if ($winlibsPkg) {
    $mingwBin = Get-ChildItem $winlibsPkg.FullName -Recurse -Directory -Filter "bin" -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName "gcc.exe") } |
        Select-Object -First 1
    if ($mingwBin) { $extra += $mingwBin.FullName }
}

foreach ($p in $extra) {
    if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
        $env:PATH = "$p;$env:PATH"
    }
}
