#!/bin/bash
# Builds the two bench exes: base shaders (109858f603) and PR 61 shaders (this branch), into bench_combo2/exe/.
# usage (checkout root, on solari8-combo-bench-61): bash bench_combo2/build.sh
set -e
H=$(cd "$(dirname "$0")" && pwd)
cd "$H/.."
mkdir -p "$H/exe" "$H/bin"
# The workspace needs rust 1.100+: set RUSTUP_TOOLCHAIN if your default toolchain is older
F="bevy/bevy_solari bevy/https bevy/free_camera bevy/dlss zero_day/dlss bevy/embedded_watcher"
for set in base 61; do
  if [ $set = base ]; then git checkout 109858f603 -- crates/bevy_solari/src; else git checkout HEAD -- crates/bevy_solari/src; fi
  CARGO_INCREMENTAL=0 cargo build --release --locked -p bevy -p zero_day --example solari --bin zero_day --features "$F"
  cp target/release/examples/solari.exe "$H/exe/solari-$set.exe"
  cp target/release/zero_day.exe "$H/exe/zero_day-$set.exe"
  grep -c -a brdf_eval_context "$H/exe/solari-$set.exe" || true
done
git checkout HEAD -- crates/bevy_solari/src
echo "built: $(ls "$H/exe")"
