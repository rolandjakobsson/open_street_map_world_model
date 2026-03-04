#!/usr/bin/env bash
# Creates a Python virtual environment and installs all dependencies.
# Usage:  bash setup.sh
# Then activate with:  source .venv/bin/activate

set -e

PYTHON=${PYTHON:-python3.10}   # override with: PYTHON=python3.11 bash setup.sh
VENV_DIR=".venv"

# ── 1. Check Python version ──────────────────────────────────────────────────
if ! command -v "$PYTHON" &>/dev/null; then
    echo "ERROR: '$PYTHON' not found. Install Python 3.10 or set the PYTHON env var."
    exit 1
fi

PY_VER=$("$PYTHON" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Using Python $PY_VER  ($("$PYTHON" -c 'import sys; print(sys.executable)'))"

# ── 2. Create venv ───────────────────────────────────────────────────────────
if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment '$VENV_DIR' already exists – skipping creation."
else
    echo "Creating virtual environment in '$VENV_DIR'..."
    "$PYTHON" -m venv "$VENV_DIR"
fi

# ── 3. Activate & install ────────────────────────────────────────────────────
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

echo "Upgrading pip..."
pip install --upgrade pip --quiet

echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

echo ""
echo "✓ Setup complete!"
echo ""
echo "Activate your environment with:"
echo "  source $VENV_DIR/bin/activate"
