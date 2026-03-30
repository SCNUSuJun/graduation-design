#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${1:-python}"

"$PYTHON_BIN" -m pip install --upgrade pip

# SMB shares may block .DS_Store files; pydeck wheel currently contains them.
# Install streamlit without deps, then install explicit runtime dependencies.
"$PYTHON_BIN" -m pip install --no-deps streamlit==1.50.0
"$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements-platform.txt"

echo "Platform dependencies installed. pydeck remains optional."
