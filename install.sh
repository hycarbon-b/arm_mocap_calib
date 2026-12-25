#!/usr/bin/env bash
set -euo pipefail

# ARM Multi-Camera Optical MoCap Calibration Console — One-line Bash Installer
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/hycarbon-b/arm_mocap_calib/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/hycarbon-b/arm_mocap_calib/main/install.sh | bash -s -- --start --mode virtual

REPO_URL="${MOCAP_REPO_URL:-https://github.com/hycarbon-b/arm_mocap_calib.git}"
BRANCH="${MOCAP_BRANCH:-main}"
INSTALL_DIR="${MOCAP_INSTALL_DIR:-$HOME/.local/share/arm_mocap_calib}"
BIN_DIR="${MOCAP_BIN_DIR:-$HOME/.local/bin}"
PORT="${MOCAP_PORT:-8000}"
MODE="${MOCAP_MODE:-auto}"
AUTO_START=0
SKIP_APT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --start) AUTO_START=1; shift ;;
    --no-apt) SKIP_APT=1; shift ;;
    -h|--help)
      cat <<'USAGE'
arm_mocap_calib installer (Linux / ARM SBC / macOS)

Options:
  --dir <path>      Install directory (default: ~/.local/share/arm_mocap_calib)
  --branch <ref>    Git branch or tag (default: main)
  --port <port>     Default web UI port (default: 8000)
  --mode <mode>     Default mode: auto | virtual | hardware (default: auto)
  --start           Start the web console immediately after installation
  --no-apt          Skip optional Debian/Ubuntu apt runtime package check
USAGE
      exit 0
      ;;
    *) echo "[install] Unknown option: $1" >&2; exit 1 ;;
  esac
done

echo "============================================================"
echo "  ARM MoCap Auto-Calibration Console Installer"
echo "  Target: $INSTALL_DIR ($BRANCH)"
echo "============================================================"

# 1. Optional Debian/Ubuntu ARM runtime packages (for OpenCV & V4L2 USB UVC)
if [[ "$SKIP_APT" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
  MISSING_PKGS=()
  for pkg in git python3 python3-venv python3-pip libglib2.0-0 v4l-utils; do
    dpkg -s "$pkg" >/dev/null 2>&1 || MISSING_PKGS+=("$pkg")
  done
  if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
    echo "[1/5] Installing system packages: ${MISSING_PKGS[*]}"
    if [[ "$(id -u)" -eq 0 ]]; then
      apt-get update -qq && apt-get install -y -qq "${MISSING_PKGS[@]}"
    elif command -v sudo >/dev/null 2>&1; then
      sudo apt-get update -qq && sudo apt-get install -y -qq "${MISSING_PKGS[@]}"
    else
      echo "[warn] Missing packages (${MISSING_PKGS[*]}), but sudo is unavailable. Continuing..."
    fi
  else
    echo "[1/5] System runtime packages already satisfied."
  fi
else
  echo "[1/5] Skipping apt package check."
fi

# 2. Verify Python 3.9+ and git
if ! command -v python3 >/dev/null 2>&1; then
  echo "[error] python3 is required (3.9+)." >&2
  exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  echo "[error] git is required." >&2
  exit 1
fi

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "[2/5] Using Python $PY_VER ($(command -v python3))"

# 3. Clone or update repository
mkdir -p "$(dirname "$INSTALL_DIR")"
if [[ -d "$INSTALL_DIR/.git" ]]; then
  echo "[3/5] Updating existing installation in $INSTALL_DIR ..."
  git -C "$INSTALL_DIR" fetch --tags origin
  git -C "$INSTALL_DIR" checkout "$BRANCH"
  git -C "$INSTALL_DIR" pull --ff-only origin "$BRANCH" || true
else
  echo "[3/5] Cloning $REPO_URL ($BRANCH) into $INSTALL_DIR ..."
  git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$INSTALL_DIR"
fi

# 4. Create isolated virtualenv and install dependencies
VENV_DIR="$INSTALL_DIR/.venv"
if [[ ! -d "$VENV_DIR" ]]; then
  echo "[4/5] Creating Python virtual environment ..."
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -m pip install --upgrade pip -q
echo "[4/5] Installing Python dependencies (FastAPI, OpenCV, SciPy) ..."
"$VENV_DIR/bin/pip" install -r "$INSTALL_DIR/requirements.txt"

# 5. Install user CLI wrapper
mkdir -p "$BIN_DIR"
LAUNCHER="$BIN_DIR/arm-mocap-calib"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$INSTALL_DIR"
exec "$VENV_DIR/bin/python" "$INSTALL_DIR/run_app.py" "\$@"
EOF
chmod +x "$LAUNCHER"

# Also link into /usr/local/bin when possible so `arm-mocap-calib` works immediately without reloading PATH
GLOBAL_LINK="/usr/local/bin/arm-mocap-calib"
LINKED_GLOBAL=0
if [[ -w "/usr/local/bin" ]]; then
  ln -sf "$LAUNCHER" "$GLOBAL_LINK" && LINKED_GLOBAL=1
elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
  sudo ln -sf "$LAUNCHER" "$GLOBAL_LINK" && LINKED_GLOBAL=1
fi

# Persist BIN_DIR in shell rc if not already on PATH
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
  for rc in "$HOME/.bashrc" "$HOME/.zshrc" "$HOME/.profile"; do
    if [[ -f "$rc" ]] && ! grep -Fq "$BIN_DIR" "$rc"; then
      printf '\nexport PATH="%s:$PATH"\n' "$BIN_DIR" >> "$rc"
    fi
  done
fi

echo "[5/5] Installed launcher: $LAUNCHER"
if [[ "$LINKED_GLOBAL" -eq 1 ]]; then
  echo "      Global symlink:     $GLOBAL_LINK"
fi
echo ""
echo "Installation complete!"
if [[ "$LINKED_GLOBAL" -eq 1 ]] || [[ ":$PATH:" == *":$BIN_DIR:"* ]]; then
  echo "  Run (Virtual 6-cam Lab Mode):  arm-mocap-calib --mode virtual --port $PORT"
  echo "  Run (Physical USB UVC Mode):   arm-mocap-calib --mode hardware --port $PORT"
else
  echo "  Run now (without reloading shell):"
  echo "    $LAUNCHER --mode virtual --port $PORT"
  echo "  Or reload PATH first:"
  echo "    export PATH=\"$BIN_DIR:\$PATH\" && arm-mocap-calib --mode virtual --port $PORT"
fi
echo "  Run E2E self-test:             $VENV_DIR/bin/python $INSTALL_DIR/tests/test_e2e_calibration.py"

if [[ "$AUTO_START" -eq 1 ]]; then
  echo ""
  echo "Starting ARM MoCap Calibration Console on port $PORT (mode=$MODE)..."
  exec "$LAUNCHER" --mode "$MODE" --port "$PORT"
fi
