#!/usr/bin/env bash
# Native HIP engine and tests; no vision dependency. ROCm must support both selected targets.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HP=${ROCM_PATH:-/opt/rocm}
ARCHS=${STRATA_HIP_ARCHS:-gfx1100;gfx1151}
BUILD=${BUILD_DIR:-$ROOT/build-hip-rdna-v9}
CXX_HIP=${HIP_CXX:-$HP/llvm/bin/clang++}
if [[ ! -x "$CXX_HIP" && -x "$HP/lib/llvm/bin/clang++" ]]; then CXX_HIP=$HP/lib/llvm/bin/clang++; fi
[[ -x "$CXX_HIP" ]] || { echo "HIP compiler missing: $CXX_HIP" >&2; exit 1; }
export ROCM_PATH="$HP" HIP_PATH="$HP" HIP_PLATFORM=amd
export LD_LIBRARY_PATH="$HP/lib:$HP/lib64:${LD_LIBRARY_PATH:-}"
EXTRA=()
if [[ -d "$HP/lib/llvm/amdgcn/bitcode" ]]; then EXTRA+=("-DCMAKE_HIP_FLAGS=--rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode"); fi
cmake -S "$ROOT/engine" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON -DSTRATA_PORTABLE=ON \
  "-DCMAKE_HIP_ARCHITECTURES=$ARCHS" "-DCMAKE_HIP_COMPILER=$CXX_HIP" \
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$HP" "-DCMAKE_PREFIX_PATH=$HP;${CMAKE_PREFIX_PATH:-}" "${EXTRA[@]}" "$@"
cmake --build "$BUILD" -j "${JOBS:-$(nproc)}"
ctest --test-dir "$BUILD" --output-on-failure --timeout 900 -j "${TEST_JOBS:-1}"
