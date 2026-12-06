#!/bin/bash
# Builds one exe per variant (shaders compiled in, no hot reload) for dist.sh: exe/{solari,zero_day}-d-<variant>.exe.
# usage (checkout root, on solari8-combo-bench-61): bash bench_combo2/build_dist.sh [variant...]  (default: all 8)
set -e
H=$(cd "$(dirname "$0")" && pwd)
cd "$H/.."
mkdir -p "$H/exe" "$H/bin"
# The workspace needs rust 1.100+: set RUSTUP_TOOLCHAIN if your default toolchain is older
F="bevy/bevy_solari bevy/https bevy/free_camera bevy/dlss zero_day/dlss bevy/embedded_watcher"
vars=("$@"); [ ${#vars[@]} = 0 ] && vars=(base live 62 62live 61 61live 6162 all)
for v in "${vars[@]}"; do
  case $v in base|live|62|62live) git checkout 109858f603 -- crates/bevy_solari/src;; *) git checkout HEAD -- crates/bevy_solari/src;; esac
  (cd "$H/variants/$v" && find crates -type f) | while read -r f; do cp "$H/variants/$v/$f" "$f"; done
  CARGO_INCREMENTAL=0 cargo build --release --locked -p bevy -p zero_day --example solari --bin zero_day --features "$F"
  cp target/release/examples/solari.exe "$H/exe/solari-d-$v.exe"
  cp target/release/zero_day.exe "$H/exe/zero_day-d-$v.exe"
  echo "$v: brdf_eval_context $(grep -c -a brdf_eval_context "$H/exe/solari-d-$v.exe" || true), primary_glossy $(grep -c -a primary_glossy "$H/exe/solari-d-$v.exe" || true), workgroup_size(8, 4 $(grep -c -a 'workgroup_size(8, 4' "$H/exe/solari-d-$v.exe" || true)"
done
git checkout HEAD -- crates/bevy_solari/src
echo "built: $(ls "$H/exe")"
