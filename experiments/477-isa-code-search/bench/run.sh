#!/bin/bash
# run.sh [ROOT GPU LOCK]: build both waves, then run everything under one hold of the card's lock (~20 s); results out/r<W>.txt
# 4th argument: only the sequences
R=${1:-/data/w490}; G=${2:-0}; LK=${3:-/root/card0.lock}; cd $R; CL=/opt/rocm/llvm/bin/clang; [ -x $CL ] || CL=/opt/rocm/lib/llvm/bin/clang
for w in 32 64; do python3 bench/gen.py isa/isa_valu.json $CL out $w $4 || exit 1; done
g++ -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include bench/host.cpp -o out/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || exit 1
export HIP_VISIBLE_DEVICES=$G; flock -w 14000 $LK bash -c 'for w in 32 64; do n=$(python3 -c "import json;print(len(json.load(open(\"out/k$w.json\"))))"); timeout 120 out/host out/k$w.co $n $w > out/r$w.part && mv out/r$w.part out/r$w.txt; done; date'
wc -l out/r32* out/r64*; echo DONE
