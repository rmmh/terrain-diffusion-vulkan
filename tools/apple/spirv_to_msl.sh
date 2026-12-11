#!/bin/bash
# Translates every compiled SPIR-V shader to Metal Shading Language the way MoltenVK would (SPIRV-Cross, MSL 3.0,
# descriptor bindings 0-4 -> buffer(0..4), push constants -> buffer(8), simdgroup size 32), and on macOS also
# compiles each result with the real Metal compiler. See APPLE.md.
#
#   tools/apple/spirv_to_msl.sh [spirv-cross binary] [output dir]
#
# Needs: ./gradlew compileShaders first; spirv-cross (Vulkan SDK, `brew install spirv-cross`, or built from
# https://github.com/KhronosGroup/SPIRV-Cross); on macOS, Xcode (xcrun metal) for the compile step.
# Expected: every shader passes except conv_cm_* (cooperative matrix; MoltenVK never selects those paths).
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SC=${1:-spirv-cross}
OUT=${2:-/tmp/terrain-diffusion-mc/msl}
SPV="$ROOT/build/generated/shaders/terrain-diffusion-mc/shaders"
mkdir -p "$OUT"
ARGS=(--msl --msl-version 30000
      --msl-resource-binding 0 0 0 0 0 --msl-resource-binding 0 1 1 0 0 --msl-resource-binding 0 2 2 0 0
      --msl-resource-binding 0 3 3 0 0 --msl-resource-binding 0 4 4 0 0
      --msl-resource-binding 4294967295 0 8 0 0
      --msl-fixed-subgroup-size 32 --msl-force-native-arrays)
METAL=0
if [[ $(uname) == Darwin ]] && xcrun -sdk macosx -f metal >/dev/null 2>&1; then METAL=1; fi
fail=0
for f in "$SPV"/*.spv; do
  n=$(basename "$f" .spv)
  if "$SC" "${ARGS[@]}" "$f" --output "$OUT/$n.metal" 2>"$OUT/$n.err"; then
    r="MSL ok"
    if [[ $METAL == 1 ]]; then
      if xcrun -sdk macosx metal -std=metal3.0 -c "$OUT/$n.metal" -o "$OUT/$n.air" 2>>"$OUT/$n.err"; then
        r="$r, metal ok"
      else
        r="$r, METAL COMPILE FAILED (see $OUT/$n.err)"; [[ $n == conv_cm_* ]] || fail=1
      fi
    fi
  else
    r="SPIRV-Cross failed: $(head -c 200 "$OUT/$n.err")"; [[ $n == conv_cm_* ]] || fail=1
  fi
  printf "%-26s %s\n" "$n" "$r"
done
exit $fail
