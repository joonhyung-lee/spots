#!/bin/sh
# Run from the repository root. Pass a separate Pages checkout as the argument.
set -eu
out="${1:?Pass the Pages checkout path}/demo"
web=demo/placement/web
deps=$(mktemp -d)
trap 'rm -rf "$deps"' EXIT
npm install --prefix "$deps" --no-audit --no-fund @mujoco/mujoco@3.11.0 three@0.180.0 esbuild@0.25.10
modules="$deps/node_modules"
licenses=$(python -c 'import importlib.metadata as m; d=m.distribution("mujoco"); assert d.version=="3.11.0"; print(next(d.locate_file(p).parent for p in d.files if str(p).endswith("licenses/LICENSES_THIRD_PARTY.md")))')
python -m demo.placement.export_web "$out/data"
python -m demo.placement.arm "$out/data"
mkdir -p "$out/gallery"
cp "$web"/../gallery/*.gif "$web"/../gallery/white-rack.png "$out/gallery/"
cp "$web/index.html" "$web/physics.js" "$out/"
cp "$modules/@mujoco/mujoco/mujoco.js" "$modules/@mujoco/mujoco/mujoco.wasm" "$out/"
cp "$modules/three/LICENSE" "$out/THREE-LICENSE.txt"
cp "$licenses/LICENSE" "$out/MUJOCO-LICENSE.txt"
cp "$licenses/LICENSES_THIRD_PARTY.md" "$out/THIRD-PARTY.txt"
NODE_PATH="$modules" "$modules/.bin/esbuild" "$web/app.js" --bundle --minify --format=esm --outfile="$out/app.js"
