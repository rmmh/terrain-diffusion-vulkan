#!/usr/bin/env bash
# End-to-end smoke test on a Fabric dedicated server. Hard limit: 55 s wall time.
#
# Usage: tools/server_smoke_test.sh <server dir> <mod jar> [inference.device]
#   <server dir>: a Fabric server (fabric-server.jar, eula.txt) whose terrain-diffusion-vulkan-models/ already
#                 holds the model files (downloading takes minutes). The mod needs no Fabric API.
#   <mod jar>:    e.g. build/libs/terrain-diffusion-vulkan-<version>+1.21.11-fabric.jar from ./gradlew mcJars.
# For every per-release jar (Fabric, Forge, NeoForge) with loaders installed automatically, use mc/loom/verify.py.
# Creates a fresh world with the terrain diffusion preset, waits for spawn selection, force-loads a
# 64-chunk area, and prints the mod's log lines plus timings. Exit code 0 only if everything completed.
set -u
SERVER=$1; JAR=$(realpath "$2"); DEVICE=${3:-auto}
JAVA=${JAVA:-/usr/lib/jvm/java-21-openjdk/bin/java}
DEADLINE=$((SECONDS + 55))
cd "$SERVER" || exit 2
rm -rf world logs/latest.log server.out cmd
rm -f mods/terrain-diffusion-*.jar && cp "$JAR" mods/ || exit 2
mkdir -p config
printf 'inference.device=%s\nvalidate_model=false\n' "$DEVICE" > config/terrain-diffusion-vulkan.properties
touch server.properties
sed -i '/^level-type=/d' server.properties
echo 'level-type=terrain-diffusion-mc\:terrain_diffusion' >> server.properties
: > cmd
# Commands are appended to a plain file; tail -f feeds them to the server without blocking.
(tail -f cmd | timeout 54 "$JAVA" -Xmx6G -jar fabric-server.jar nogui > server.out 2>&1) &
RUNNER=$!
wait_for() { # pattern
    while ((SECONDS < DEADLINE)); do
        grep -qE "$1" server.out 2>/dev/null && return 0
        grep -qE 'Exception|This crash report|Failed to start' server.out 2>/dev/null && return 1
        sleep 0.25
    done
    return 1
}
ok=1
T0=$SECONDS
if wait_for 'Done \('; then
    echo "server ready after $((SECONDS - T0)) s"
    T1=$SECONDS
    echo 'forceload add -1100 -1100 -973 -973' >> cmd
    if wait_for 'Marked [0-9]+ chunks'; then echo "forceload of 64 chunks took $((SECONDS - T1)) s"; else ok=0; fi
else
    ok=0
fi
echo stop >> cmd
while kill -0 $RUNNER 2>/dev/null && ((SECONDS < DEADLINE + 3)); do sleep 0.25; done
pkill -P $RUNNER 2>/dev/null; kill $RUNNER 2>/dev/null
grep -E 'terrain|Terrain|Vulkan|inference|Model|Done \(|Exception|ERROR|Marked|keep up|Caused by' server.out \
    | grep -vE '^\s+[|\\-]|flite|asset .* (verified|without SHA)' | head -40
((ok)) && echo "SMOKE TEST PASSED in $((SECONDS - T0)) s" || { echo "SMOKE TEST FAILED"; exit 1; }
