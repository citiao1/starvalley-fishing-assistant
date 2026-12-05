param(
    [ValidateSet("auto", "directml", "cuda")]
    [string]$Provider = "auto",
    [switch]$KeepBuild,
    [string]$DistPath = "",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonCandidates = @(
    $PythonExe,
    (Join-Path $root ".venv\Scripts\python.exe"),
    (Join-Path $root "tools\python312_portable\python.exe"),
    (Join-Path $root "build\python312-venv\Scripts\python.exe"),
    (Join-Path $root "build\python-env\bin\python.exe"),
    (Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)
)
$python = $pythonCandidates | Where-Object {
    $_ -and (Test-Path -LiteralPath $_)
} | Select-Object -First 1
$dist = Join-Path $root "dist"
if (-not [string]::IsNullOrWhiteSpace($DistPath)) {
    $dist = [IO.Path]::GetFullPath((Join-Path $root $DistPath))
}
$name = if ($Provider -eq "auto") { "星湾自动钓鱼助手" } else { "星湾自动钓鱼助手_$Provider" }

if ([string]::IsNullOrWhiteSpace($python)) {
    throw "No usable 64-bit Python environment found. Checked: $($pythonCandidates -join ', ')"
}
& $python -c "import struct, cv2, numpy, PySide6, onnxruntime, PyInstaller, pefile; assert struct.calcsize('P') == 8, '64-bit Python is required'"
if ($LASTEXITCODE -ne 0) {
    throw "Python must be 64-bit with requirements.txt and the selected ONNX runtime installed. Use -PythonExe to select an environment."
}
if (-not (Test-Path -LiteralPath (Join-Path $root "models\best.onnx"))) {
    throw "ONNX model not found"
}

Push-Location $root
$pyinstallerCache = Join-Path $root "build\.pyinstaller-cache"
New-Item -ItemType Directory -Force -Path $pyinstallerCache | Out-Null
$previousPyInstallerConfig = $env:PYINSTALLER_CONFIG_DIR
$env:PYINSTALLER_CONFIG_DIR = $pyinstallerCache
$versionFile = Join-Path $root "build\version-info.txt"
& $python (Join-Path $root "release_tools\write_version_info.py") $versionFile
if ($LASTEXITCODE -ne 0) { throw "Failed to write executable version metadata" }
$pyinstallerArgs = @(
    "--noconfirm",
    "--clean",
    "--onedir",
    "--windowed",
    "--uac-admin",
    "--distpath", $dist,
    "--name", $name,
    "--icon", "assets\app_icon.ico",
    "--version-file", $versionFile,
    "--add-data", "models\best.onnx;models",
    "--add-data", "templates;templates",
    "--add-data", "assets\app_icon.ico;assets",
    "--add-data", "assets\planet-background.webp;assets",
    "--add-data", "assets\up.svg;assets",
    "--add-data", "assets\down.svg;assets",
    "--add-data", "assets\hdr_tonemap.hlsl;assets",
    "--hidden-import", "onnxruntime",
    "--hidden-import", "onnxruntime.capi.onnxruntime_pybind11_state",
    "--collect-all", "onnxruntime",
    "--hidden-import", "opencv_feed_zero",
    "--collect-all", "dxcam",
    "--collect-all", "windows_capture",
    "--collect-submodules", "winrt",
    "--add-data", "models\best_448x768.onnx;models"
)
if (Test-Path -LiteralPath (Join-Path $root "models\patrol_landmarks.onnx")) {
    $pyinstallerArgs += @("--add-data", "models\patrol_landmarks.onnx;models")
}
$pyinstallerArgs += @(
    "--hidden-import", "PySide6.QtCore",
    "--hidden-import", "PySide6.QtGui",
    "--hidden-import", "PySide6.QtWidgets",
    "--hidden-import", "dxcam._libs.d3d11",
    "--hidden-import", "dxcam._libs.dxgi",
    "--hidden-import", "dxcam._libs.user32",
    "--exclude-module", "torch",
    "--exclude-module", "torchvision",
    "--exclude-module", "ultralytics",
    "--exclude-module", "onnx",
    "--exclude-module", "onnxslim",
    "--exclude-module", "sympy",
    "--exclude-module", "matplotlib",
    "--exclude-module", "pandas",
    "--exclude-module", "scipy",
    "run_app_onnx.py"
)
$originalPath = $env:PATH
try {
    $env:PATH = (($originalPath -split ';') | Where-Object {
        $_ -and ($_ -notmatch '(?i)\\poppler(\\|$)')
    }) -join ';'
    $env:FISHING_ASSISTANT_BACKEND = "onnx"
    $env:FISHING_ASSISTANT_ONNX_PROVIDER = $Provider
    & $python -m PyInstaller @pyinstallerArgs
    $buildExitCode = $LASTEXITCODE
}
finally {
    $env:PATH = $originalPath
    if ($null -eq $previousPyInstallerConfig) {
        Remove-Item Env:PYINSTALLER_CONFIG_DIR -ErrorAction SilentlyContinue
    } else {
        $env:PYINSTALLER_CONFIG_DIR = $previousPyInstallerConfig
    }
    Remove-Item Env:FISHING_ASSISTANT_BACKEND -ErrorAction SilentlyContinue
    Remove-Item Env:FISHING_ASSISTANT_ONNX_PROVIDER -ErrorAction SilentlyContinue
}
Pop-Location

if ($buildExitCode -ne 0) {
    throw "PyInstaller failed with exit code $buildExitCode"
}

$releaseDir = Join-Path $dist $name
& $python (Join-Path $root "onnx_tools\verify_packaged_icu.py") $releaseDir
if ($LASTEXITCODE -ne 0) {
    throw "Packaged ICU dependency validation failed"
}
Write-Host "ONNX build complete: $releaseDir"

if (-not $KeepBuild) {
    $buildDir = [IO.Path]::GetFullPath((Join-Path $root "build\$name"))
    $rootDir = [IO.Path]::GetFullPath($root).TrimEnd('\') + '\'
    if (-not $buildDir.StartsWith($rootDir, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove build directory outside project root: $buildDir"
    }
    if (Test-Path -LiteralPath $buildDir) {
        Remove-Item -LiteralPath $buildDir -Recurse -Force
    }
}
