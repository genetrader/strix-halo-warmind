#!/usr/bin/env bash
# Link the 1132 remote DSpark and layer-39 helper against the lab engine archives.
set -euo pipefail
: "${ENGINE_ROOT:?Specify the compatible engine source directory}"
: "${ENGINE_BUILD:?Specify the matching engine build directory}"
: "${ROCM_PATH:?Specify the ROCm directory}"
: "${TRELLIS_LIB:?Specify the path to libstrix_trellis.a}"
if [[ $# != 1 ]]; then echo "Usage: bash build.sh NEW_OUTPUT_DIR" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
cc="${HIP_CLANG:-$ROCM_PATH/lib/llvm/bin/clang++}"
libs=()
for name in strix_ds41_device_forward strix_dist strix_ds41_pipeline_front strix_ds41_session strix_deepseek41_model_description strix_ds41_spec_tail strix_serve strix_ds41_prepared_load strix_ds41_layer_hip strix_ds41_prefill_hip strix_ds41_attention_hip strix_ds41_trellis_hip strix_trellis strix_hip_rot_lut strix_ds41_pipeline strix_dist_stream strix_ds41_prefill strix_ds41_runtime strix_ds41_layer strix_engram strix_ds41_attention strix_ds41_trellis strix_ds41_native_fp8 strix_family_deepseek41 strix_model_graph strix_weight_archive strix_ds41_dspark_hip strix_ds41_hip strix_ds41_dspark strix_ds41_formats strix_core strix_session strix_state_cache strix_serve_json strix-weight strix_cpu_isa strix_arithmetic_lineage strix_levers_registry strix_spec strix_token_sampling strix_lookup strix_serve_config strix_device_hip strix_power strix_deploy strix_device strix_model_description strix_residency strix_cohort_passes; do
  file="$ENGINE_BUILD/lib$name.a"
  if [[ $name == strix_trellis ]]; then file="$TRELLIS_LIB"; fi
  if [[ ! -f "$file" ]]; then echo "Missing $file" >&2; exit 1; fi
  libs+=("$file")
done
mkdir -- "$1"
args=(-O3 -DNDEBUG -std=gnu++20 -I"$here/.." -I"$ENGINE_ROOT/include" -I"$ENGINE_ROOT/src"
      -I"$ENGINE_BUILD/generated" -isystem "$ROCM_PATH/include")
if [[ -n "${GCC_TOOLCHAIN:-}" ]]; then args+=(--gcc-toolchain="$GCC_TOOLCHAIN"); fi
hip=(--rocm-path="$ROCM_PATH" --offload-arch=gfx1151 -mno-wavefrontsize64
     -DSTRIX_HIP_COMPACT_PREFILL_STORAGE=1 -D__HIP_ROCclr__=1
     -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
"$cc" "${args[@]}" -c "$here/remote203.cpp" -o "$1/remote.o"
"$cc" "${args[@]}" "${hip[@]}" -c "$here/experts203.hip" -o "$1/experts.o"
"$cc" -I"$here" "${args[@]}" "${hip[@]}" -I"$ENGINE_ROOT/src/deepseek41/dspark" -c "$here/device.hip" -o "$1/device.o"
"$cc" "${args[@]}" --rocm-path="$ROCM_PATH" --offload-arch=gfx1151 "$1/remote.o" "$1/experts.o" "$1/device.o" \
  -Wl,--start-group "${libs[@]}" -Wl,--end-group -L"$ROCM_PATH/lib" -lamdhip64 -l:libcrypto.so.3 -pthread -o "$1/helper"
