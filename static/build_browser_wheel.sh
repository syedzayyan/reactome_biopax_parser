#!/usr/bin/env bash
# Builds reactome_graphs into a pure-Python wheel for the Pyodide (browser)
# side of index.html. Re-run this after changing anything under
# reactome_graphs/ so the browser picks up the new code.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$REPO_ROOT"
uv build --wheel --out-dir "$SCRIPT_DIR/dist"

echo
echo "Built static/dist/$(ls "$SCRIPT_DIR/dist" | grep '\.whl$' | tail -1)"
echo "Serve the repo root over HTTP (Pyodide needs http(s), not file://), e.g.:"
echo "  python3 -m http.server 8000"
echo "then open http://localhost:8000/index.html"
