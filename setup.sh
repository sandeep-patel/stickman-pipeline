#!/usr/bin/env bash
# One-time setup for the stick-figure Shorts pipeline (macOS).
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Checking system dependencies"
if ! command -v ffmpeg >/dev/null 2>&1; then
  if ! command -v brew >/dev/null 2>&1; then
    echo "Homebrew is required to install ffmpeg. Install it from https://brew.sh and re-run." >&2
    exit 1
  fi
  echo "    installing ffmpeg via Homebrew..."
  brew install ffmpeg
fi
echo "    ffmpeg: $(ffmpeg -version | head -n1 | cut -d' ' -f1-3)"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "python3 not found. Install it with: brew install python" >&2
  exit 1
fi
echo "    python: $("$PY" --version)"

echo "==> Creating virtual environment (.venv)"
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt

cat <<'EOF'

Setup complete.

  source .venv/bin/activate
  python run_pipeline.py --demo --open          # 4-character test, no API keys needed

For real stories, export both keys first:

  export ANTHROPIC_API_KEY=...   # script + cast (Claude)
  export GEMINI_API_KEY=...      # background + character art (Gemini image model)
  python run_pipeline.py --topic "customer returns a 5 year old toaster" --theme "appliance store"

EOF
