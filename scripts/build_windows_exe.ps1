# Build standalone Windows x64 executable with PyInstaller
# Run on Windows: powershell -ExecutionPolicy Bypass -File scripts\build_windows_exe.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3 -m venv .venv
}

$Py = ".\.venv\Scripts\python.exe"
$Pip = ".\.venv\Scripts\pip.exe"

& $Py -m pip install --upgrade pip
& $Pip install -r requirements.txt pyinstaller

& $Py -m PyInstaller --clean --noconfirm arm_mocap_calib.spec

$DistDir = Join-Path $Root "dist\arm_mocap_calib"
$OutZip = Join-Path $Root "dist\arm_mocap_calib-windows-x64-exe.zip"
if (Test-Path $OutZip) { Remove-Item -Force $OutZip }
Compress-Archive -Path $DistDir -DestinationPath $OutZip -Force

Write-Host "Built standalone Windows bundle: $OutZip" -ForegroundColor Green
