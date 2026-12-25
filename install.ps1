# ARM Multi-Camera Optical MoCap Calibration Console — Windows PowerShell Installer
# Usage:
#   irm https://raw.githubusercontent.com/hycarbon-b/arm_mocap_calib/main/install.ps1 | iex

$ErrorActionPreference = "Stop"

$RepoOwner = "hycarbon-b"
$RepoName = "arm_mocap_calib"
$Branch = if ($env:MOCAP_BRANCH) { $env:MOCAP_BRANCH } else { "main" }
$InstallDir = if ($env:MOCAP_INSTALL_DIR) { $env:MOCAP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA $RepoName }

Write-Host "============================================================" -ForegroundColor Yellow
Write-Host "  ARM MoCap Auto-Calibration Console — Windows Installer" -ForegroundColor Yellow
Write-Host "  Target: $InstallDir" -ForegroundColor Gray
Write-Host "============================================================" -ForegroundColor Yellow

# 1. Check Python 3
$PyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    try { & py -3 --version | Out-Null; $PyCmd = @("py", "-3") } catch {}
}
if (-not $PyCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    try { & python --version | Out-Null; $PyCmd = @("python") } catch {}
}
if (-not $PyCmd) {
    Write-Error "Python 3.9+ not found. Please install Python 3 from https://www.python.org/downloads/windows/ (check 'Add python.exe to PATH')."
    exit 1
}

# 2. Download or update repository
if ((Get-Command git -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $InstallDir ".git"))) {
    Write-Host "[1/4] Updating existing repository..."
    git -C $InstallDir fetch --tags origin
    git -C $InstallDir checkout $Branch
    git -C $InstallDir pull --ff-only origin $Branch
} elseif (Get-Command git -ErrorAction SilentlyContinue) {
    Write-Host "[1/4] Cloning $RepoOwner/$RepoName ($Branch)..."
    New-Item -ItemType Directory -Force -Path (Split-Path $InstallDir) | Out-Null
    git clone --depth 1 --branch $Branch "https://github.com/$RepoOwner/$RepoName.git" $InstallDir
} else {
    Write-Host "[1/4] Downloading archive from GitHub..."
    $ZipUrl = "https://github.com/$RepoOwner/$RepoName/archive/refs/heads/$Branch.zip"
    $TmpZip = Join-Path $env:TEMP "$RepoName-$Branch.zip"
    $TmpExtract = Join-Path $env:TEMP "$RepoName-extract"
    Invoke-WebRequest -Uri $ZipUrl -OutFile $TmpZip -UseBasicParsing
    if (Test-Path $TmpExtract) { Remove-Item -Recurse -Force $TmpExtract }
    Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force
    $Inner = Get-ChildItem -Directory $TmpExtract | Select-Object -First 1
    if (Test-Path $InstallDir) { Remove-Item -Recurse -Force $InstallDir }
    Move-Item -Path $Inner.FullName -Destination $InstallDir
    Remove-Item -Force $TmpZip -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $TmpExtract -ErrorAction SilentlyContinue
}

# 3. Create venv & install Python requirements
$VenvPy = Join-Path $InstallDir ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "[2/4] Creating Python virtual environment..."
    if ($PyCmd.Count -eq 2) {
        & $PyCmd[0] $PyCmd[1] -m venv (Join-Path $InstallDir ".venv")
    } else {
        & $PyCmd[0] -m venv (Join-Path $InstallDir ".venv")
    }
}
Write-Host "[3/4] Installing dependencies (FastAPI, OpenCV, SciPy)..."
& $VenvPy -m pip install --upgrade pip -q
& (Join-Path $InstallDir ".venv\Scripts\pip.exe") install -r (Join-Path $InstallDir "requirements.txt")

# 4. Create Desktop shortcut
Write-Host "[4/4] Creating Desktop shortcut..."
try {
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut((Join-Path $Desktop "ARM MoCap Calibration.lnk"))
    $Shortcut.TargetPath = Join-Path $InstallDir "start_windows.bat"
    $Shortcut.WorkingDirectory = $InstallDir
    $Shortcut.Description = "ARM Multi-Camera Optical MoCap Calibration Console"
    $Shortcut.Save()
} catch {
    Write-Warning "Could not create desktop shortcut: $_"
}

Write-Host ""
Write-Host "Installation complete!" -ForegroundColor Green
Write-Host "  Launch via Desktop shortcut 'ARM MoCap Calibration' or run:"
Write-Host "    $InstallDir\start_windows.bat" -ForegroundColor Cyan
