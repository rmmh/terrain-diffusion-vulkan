#!/bin/bash
# Translates every compiled SPIR-V shader to Metal Shading Language the way MoltenVK would (SPIRV-Cross, MSL 3.0,
# descriptor bindings 0-4 -> buffer(0..4), push constants -> buffer(8), simdgroup size 32), and on macOS also
# compiles each result with the real Metal compiler. See APPLE.md.
#
#   tools/apple/spirv_to_msl.sh [spirv-cross binary] [output dir]
#
# Needs: ./gradlew compileShaders first; spirv-cross (Vulkan SDK, `brew install spirv-cross`, or built from
# https://github.com/KhronosGroup/SPIRV-Cross); on macOS, Xcode (xcrun metal) for the compile step, or else just the
# Command Line Tools: each result is then compiled at runtime by the Metal framework (mslcheck.swift), as MoltenVK does.
# Homebrew's spirv-cross CLI has no --msl-resource-binding; the script then lets SPIRV-Cross number the buffers
# itself (--msl-decoration-binding would put push constants on buffer(0) too). The index layout doesn't affect
# whether a shader compiles or its limits.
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
if ! "$SC" --help-msl 2>&1 | grep -q -- --msl-resource-binding; then
  ARGS=(--msl --msl-version 30000 --msl-fixed-subgroup-size 32 --msl-force-native-arrays)
fi
METAL=0
if [[ $(uname) == Darwin ]]; then
  if xcrun -sdk macosx -f metal >/dev/null 2>&1; then METAL=1
  elif swiftc -O -o "$OUT/mslcheck" "$ROOT/tools/apple/mslcheck.swift" 2>"$OUT/mslcheck.err"; then METAL=2
  else echo "no xcrun metal, and mslcheck.swift didn't build (see $OUT/mslcheck.err): translating only"; fi
fi
fail=0
for f in "$SPV"/*.spv; do
  n=$(basename "$f" .spv)
  if "$SC" "${ARGS[@]}" "$f" --output "$OUT/$n.metal" 2>"$OUT/$n.err"; then
    r="MSL ok"
    if [[ $METAL == 2 ]]; then
      if "$OUT/mslcheck" "$OUT/$n.metal" >"$OUT/$n.check" 2>>"$OUT/$n.err"; then
        r="$r, Metal runtime ok ($(grep -o 'maxThreads= *[0-9]*' "$OUT/$n.check" | tr -s ' '))"
      else
        r="$r, METAL COMPILE FAILED (see $OUT/$n.check)"; [[ $n == conv_cm_* ]] || fail=1
      fi
    elif [[ $METAL == 1 ]]; then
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
