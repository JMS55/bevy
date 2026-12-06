#!/bin/bash
# N-way hot reload inside one exe (no reload ever crosses PR 61's signature change).
# usage: grp.sh <base|61> <bistro|zeroday> <restir> <cycles> <windows> <variant>...
H=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)
W=$(cd "$H/.." && pwd -W 2>/dev/null || pwd)
set=$1; shift
cp "$H/exe/solari-$set.exe" "$H/bin/solari-run.exe" && cp "$H/exe/zero_day-$set.exe" "$H/bin/zero_day-run.exe" || exit 1
NAME_SUFFIX="_g$set" bash "$H/run.sh" "$@"
