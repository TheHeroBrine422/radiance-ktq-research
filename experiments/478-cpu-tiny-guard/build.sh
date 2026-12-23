#!/bin/bash
# build.sh KTQ_SRC OUT -- ktquant's exl3v3_tool as a CPU program: the quantiser's own sources, unedited, over shim/ and
# engine.cpp. KTQ_SRC = a ktquant checkout (root 3 = c6af85c, private repo, not copied here).
set -euo pipefail
KTQ=$(cd "$1" && pwd); OUT=$2; HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$KTQ/native/src; COM=$KTQ/native/ktqimport/common
mkdir -p "$OUT"
INC="-I$HERE/shim -I$SRC -I$COM"
F="-O3 -march=native -ffp-contract=off -fopenmp"
gcc $F -c "$COM/ktq_decode.c" -o "$OUT/ktq_decode.o"
gcc $F $INC -c "$COM/ktqi_decode.c" -o "$OUT/ktqi_decode.o"
g++ $F -std=c++17 $INC -x c++ -c "$SRC/lq_exl3v3_gpu.hip" -o "$OUT/gpu.o" -w &
g++ $F -std=c++17 -DLQ_EXL3V3_CARD=1 $INC -c "$SRC/lq_exl3v3.cpp" -o "$OUT/lq.o" &
g++ $F -std=c++17 $INC -c "$KTQ/native/tools/exl3v3_tool.cpp" -o "$OUT/tool.o" &
g++ $F -std=c++17 $INC -c "$HERE/engine.cpp" -o "$OUT/engine.o" &
for j in $(jobs -p); do wait "$j"; done
g++ -fopenmp "$OUT"/{tool,lq,gpu,engine,ktq_decode,ktqi_decode}.o -lm -o "$OUT/exl3v3_tool"
g++ $F -std=c++17 $INC -c "$HERE/tinytool.cpp" -o "$OUT/tinytool.o"
g++ -fopenmp "$OUT"/{tinytool,lq,gpu,engine,ktq_decode,ktqi_decode}.o -lm -o "$OUT/tinytool"
echo "built $OUT/exl3v3_tool $OUT/tinytool"
