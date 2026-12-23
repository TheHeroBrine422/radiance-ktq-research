#!/bin/bash
# b2.sh name "flags" ...: w487's bench (its build.sh) on w490's tree /data/w490/m
source /data/q27/tools/build-env.sh; mkdir -p /data/w490/b2/v /data/w490/b2/log; cd /data/w490/b2; S=../m/plugins/ktqi; L=/opt/rocm/llvm/bin/clang++; [ -x $L ] || L=/opt/rocm/lib/llvm/bin/clang++
SDK=/data/q27/w463/sdk2120; I="-I$S -I../m/common/ktqimport/include -I../m/common/ktqimport/common -I../m/common/ktq_arch -isystem $SDK/include/radiance -isystem $SDK/include"
F="-O3 -DNDEBUG -std=gnu++20 --offload-arch=gfx1201 -ffp-contract=off -g0 --no-offload-compress -mllvm=-amdgpu-enable-vopd=false -fPIC -fvisibility=hidden --rocm-path=/opt/rocm -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1"
one() { n=$1; fl=$2; nice -n 10 $L -x hip $F $I $fl -c $S/tests/w487_variant.hip -o v/$n.o > log/$n.log 2>&1 && $L --offload-arch=gfx1201 --hip-link --no-offload-compress -shared -Wl,-Bsymbolic v/$n.o v/pin.o -o v/$n.so -L/opt/rocm/lib -lamdhip64 >> log/$n.log 2>&1 && echo "OK $n" || echo "FAIL $n"; }
$L -x c -fPIC -O2 -c $S/pin.c -I$S -o v/pin.o; $L -O2 -std=gnu++20 -D__HIP_PLATFORM_AMD__=1 -I/opt/rocm/include $S/tests/w487_bench.cpp -o v/bench -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl > log/bench.log 2>&1 && echo OK bench || echo FAIL bench
while [ $# -gt 0 ]; do one "$1" "$2" & shift 2; done; wait; echo BUILD_DONE
