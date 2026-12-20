#!/usr/bin/env bash
# Check or compile the four translation units against a compatible engine tree.
set -euo pipefail
: "${ENGINE_ROOT:?Set ENGINE_ROOT to the matching Strix Halo engine tree}"
: "${ROCM_PATH:?Set ROCM_PATH to your ROCm installation}"
here=$(cd "$(dirname "$0")" && pwd)
compiler="${HIP_CLANG:-$ROCM_PATH/lib/llvm/bin/clang++}"
flags=(-DSTRIX_HIP_COMPACT_PREFILL_STORAGE=1 -D__HIP_ROCclr__=1
       -I"$ENGINE_ROOT/include" -I"$ENGINE_ROOT/src" -I"$here"
       --rocm-path="$ROCM_PATH" -isystem "$ROCM_PATH/include"
       -O3 -DNDEBUG -std=gnu++20 --offload-arch=gfx1151 -mno-wavefrontsize64
       -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt
       -fdenormal-fp-math=ieee)
if [[ -n "${GCC_TOOLCHAIN:-}" ]]; then flags+=(--gcc-toolchain="$GCC_TOOLCHAIN"); fi
if [[ $# == 1 && "$1" == --check ]]; then
  mode=check
elif [[ $# == 2 && "$1" == --objects ]]; then
  mode=objects
  mkdir -- "$2"
else
  echo "Usage: bash compile.sh --check | --objects NEW_OUTPUT_DIR" >&2
  exit 2
fi
for unit in frontkern1132 kernel1132 shared1383-773 shared1452-1149; do
  extras=()
  if [[ $unit == frontkern1132 ]]; then extras+=(-DSTRIX_DS41_SPLIT_WEIGHT_LDS=0); fi
  if [[ $mode == check ]]; then extras+=(-fsyntax-only); else extras+=(-c -o "$2/$unit.o"); fi
  echo "$mode $unit"
  "$compiler" "${flags[@]}" "${extras[@]}" "$here/$unit.hip"
done
