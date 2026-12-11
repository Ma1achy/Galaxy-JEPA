#!/bin/sh
set -eu
git_dir=${1:?Pass the Rosse worktree}
head=$(cat source-head.txt)
mkdir -p source
git -C "$git_dir" show "$head:tools/realism_loop/gaussian_transport_reference.py" > source/gaussian_transport_reference.py
git -C "$git_dir" show "$head:web/src/rosse-core/camera.ts" > source/camera.ts
for name in renderer.ts volumetric-lighting.ts; do
    git -C "$git_dir" show "$head:web/src/photometric/$name" > "source/$name"
done
for name in resolve-ext-volume sky-and-lensing splat-ext-volume splat-types tile-radiative-raster; do
    git -C "$git_dir" show "$head:web/src/shaders/photometric/$name.wgsl" > "source/$name.wgsl"
done
shasum -a 256 -c source-files.sha256
