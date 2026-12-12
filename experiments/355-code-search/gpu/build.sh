#!/bin/bash
# build.sh SPECS.txt [OUTDIR] -- codes_gen.h from the specs (mad is always code 0) and the gfx1201 bench binary.
# Use ROCm's own hipcc (/opt/rocm/bin/hipcc): dad1's /usr/local/bin/hipcc (a python ROCm SDK wrapper) fails to link.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=${2:-$HERE}
python3 "$HERE/codegen355.py" "$1" "$OUT/codes_gen.h"
HIPCC=${HIPCC:-/opt/rocm/bin/hipcc}
nice "$HIPCC" --offload-arch=gfx1201 -O3 -std=c++20 -I"$OUT" -I"$HERE" "$HERE/bench355.hip" -o "$OUT/bench355"
echo "built $OUT/bench355"
