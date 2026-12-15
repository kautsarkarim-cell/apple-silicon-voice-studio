#!/usr/bin/env bash
set -euo pipefail

# Apple Silicon Voice Studio — 1-Command Quickstart
# Usage:
#   bash quickstart.sh --demo   # Fast smoke test (FFmpeg Master Blueprint, zero model download)
#   bash quickstart.sh --full   # Full Apple Silicon MLX installation + manifest scaffold
#   bash quickstart.sh --help   # Show usage

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:---demo}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

case "$MODE" in
  -h|--help)
    echo "Usage: bash quickstart.sh [--demo | --full | --help]"
    echo "  --demo  Run lightweight FFmpeg Master Blueprint smoke test (default)"
    echo "  --full  Install full Apple Silicon MLX stack and initialize voice manifest"
    exit 0
    ;;
  --demo|--full)
    ;;
  *)
    echo "Error: Unknown option '$MODE'. Use --demo, --full, or --help." >&2
    exit 2
    ;;
esac

if [[ ! -f ".env" ]]; then
  cp .env.example .env
  echo "[setup] Created .env from .env.example"
fi

if [[ ! -d ".venv" ]]; then
  echo "[setup] Creating virtual environment in .venv..."
  "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip --quiet

if [[ "$MODE" == "--full" ]]; then
  echo "[setup] Installing full Apple Silicon MLX stack (requirements.txt)..."
  pip install -r requirements.txt
  python -m src.voice_studio --init-manifest
  python -m src.voice_studio --demo
  echo ""
  echo "[done] Full installation complete. Add your 8-15s WAV clips under voice-bank/ and run:"
  echo "       .venv/bin/python -m src.voice_studio --batch examples/batch_spec.example.json --lang en"
else
  echo "[setup] Installing lightweight demo dependency (imageio-ffmpeg>=0.5.1)..."
  pip install "imageio-ffmpeg>=0.5.1" --quiet
  python -m src.voice_studio --demo
  echo ""
  echo "[done] Demo verified. For full Apple Silicon MLX voice synthesis, run: bash quickstart.sh --full"
fi
