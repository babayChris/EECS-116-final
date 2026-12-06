#!/usr/bin/env bash
# Build a variant of native/imu_heading: bash scripts/build_heading_variant.sh <name> [P_NAME=value ...] -> work/heading/<name>.wasm
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; shift
source .venv-vio/bin/activate
dir=work/heading/$name; rm -rf "$dir"; mkdir -p "$dir"
cp native/imu_heading/solution.cpp native/imu_heading/CMakeLists.txt "$dir/"
{ for kv in "$@"; do echo "#define ${kv%%=*} ${kv#*=}"; done; cat native/imu_heading/params.h; } > "$dir/params.h"
sed -i "s|\${CMAKE_CURRENT_SOURCE_DIR}/../../viobench|$PWD/viobench|" "$dir/CMakeLists.txt"
viobench bundle "$dir" -o "work/heading/$name.wasm" > "work/heading/$name.bundle.log" 2>&1 || { echo "$name: build failed (work/heading/$name.bundle.log)"; exit 1; }
viobench check "work/heading/$name.wasm" > "work/heading/$name.check.log" 2>&1 || { echo "$name: check failed"; exit 1; }
echo "$name: built, $(tail -1 work/heading/$name.check.log)  sha256 $(sha256sum work/heading/$name.wasm | cut -c1-16)"
