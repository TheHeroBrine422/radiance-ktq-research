#!/bin/bash
# build.sh name "flags" ... : one variant library each, 6 at once
cd /data/w487; S=src/plugins/ktqi; mkdir -p v log; L=/opt/rocm/llvm/bin/clang++; [ -x $L ] || L=/opt/rocm/lib/llvm/bin/clang++
SDK=${SDK:-/data/w381/sdk}
I="-I$S -Isrc/common/ktqimport/include -Isrc/common/ktqimport/common -Isrc/common/ktq_arch -isystem $SDK/include/radiance -isystem $SDK/include"
F="-O3 -DNDEBUG -std=gnu++20 --offload-arch=gfx1201 -ffp-contract=off -g0 --no-offload-compress -mllvm=-amdgpu-enable-vopd=false -fPIC -fvisibility=hidden --rocm-path=/opt/rocm -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1"
one() { n=$1; fl=$2; nice -n 10 $L -x hip $F $I $fl -c $S/tests/w487_variant.hip -o v/$n.o > log/$n.log 2>&1 && $L --offload-arch=gfx1201 --hip-link --no-offload-compress -shared -Wl,-Bsymbolic v/$n.o v/pin.o -o v/$n.so.part -L/opt/rocm/lib -lamdhip64 >> log/$n.log 2>&1 && mv v/$n.so.part v/$n.so && echo "OK $n" || echo "FAIL $n"; }
nice $L -x c -fPIC -O2 -c $S/pin.c -I$S -o v/pin.o
nice $L -O2 -std=gnu++20 -D__HIP_PLATFORM_AMD__=1 -I/opt/rocm/include $S/tests/w487_bench.cpp -o v/bench -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl > log/bench.log 2>&1 && echo OK bench || echo FAIL bench
while [ $# -gt 0 ]; do while [ $(jobs -r | wc -l) -ge ${J:-6} ]; do sleep 1; done; one "$1" "$2" & shift 2; done; wait; echo BUILD_DONE
