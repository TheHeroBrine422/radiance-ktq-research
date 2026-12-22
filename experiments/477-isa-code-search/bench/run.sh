#!/bin/bash
# run.sh (on dad1, /data/w490): build both waves, run under the card's lock, results out/r<W>.txt
cd /data/w490; CL=/opt/rocm/llvm/bin/clang; [ -x $CL ] || CL=/opt/rocm/lib/llvm/bin/clang
for w in 32 64; do python3 bench/gen.py isa/isa_valu.json $CL out $w || exit 1; done
g++ -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include bench/host.cpp -o out/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || exit 1
for w in 32 64; do n=$(python3 -c "import json;print(len(json.load(open('out/k$w.json'))))"); HIP_VISIBLE_DEVICES=0 flock -w 14000 /root/card0.lock timeout 90 out/host out/k$w.co $n $w > out/r$w.part && mv out/r$w.part out/r$w.txt; wc -l out/r$w*; done
