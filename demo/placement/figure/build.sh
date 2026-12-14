#!/bin/sh
# From the repository root with the viewer environment active.
set -eu
assets="${1:-../spots-pages}/demo/data"
if [ "$#" -gt 0 ]; then shift; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python -m demo.placement.figure.data "$tmp/data.json" "$assets"
npm install --prefix "$tmp" --no-audit --no-fund three@0.180.0 esbuild@0.25.10
export NODE_PATH="$tmp/node_modules"
export PATH="$NODE_PATH/.bin:$PATH"
uv run --no-project --with playwright python demo/placement/figure/render.py "$tmp/data.json" "$assets" "$@"
