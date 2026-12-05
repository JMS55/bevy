#!/bin/bash
# usage: convert2.sh <wgsl> <entry> <out.spv>
# WGSL --naga -g (fork with hit object getters; wgpu Vulkan options, no runtime checks)--> SPIR-V with OpLine
# --add_debuginfo.py--> NonSemantic.Shader.DebugInfo.100, entry renamed `main`. Keeps the real EXT hit object ops
# (spirv-cross can't read them, so convert.sh can't).
set -e
L=/c/Users/Jasmine/Projects/solari-rtp-notes/livestate
NAGA=${NAGA:-/c/Users/Jasmine/Projects/wgpu-v31-ignore-intersection/target/release/naga.exe}
base=${3%.spv}
NAGA_UNCHECKED=1 $NAGA -g --capabilities ALL --spirv-version 1.4 --keep-coordinate-space --index-bounds-check-policy unchecked --buffer-bounds-check-policy unchecked --image-load-bounds-check-policy unchecked "$1" $base.naga.spv
python $L/add_debuginfo.py $base.naga.spv "$3" "$2"
spirv-val --target-env vulkan1.2 "$3" && echo "ok $3 ($(wc -c < "$3") bytes)"
