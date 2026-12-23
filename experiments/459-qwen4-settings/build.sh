#!/bin/bash
# build.sh KTQUANT_NATIVE_DIR OUTDIR -- libktqshim.so (needs ROCm, gfx1201); ktquant = branch wip/w473-scalesets (w460's pre-refit scales + the dead-row fixes)
set -e
K=$1; O=$2; H=$(cd "$(dirname "$0")" && pwd); mkdir -p $O; RP=/opt/rocm; export PATH=$RP/bin:$PATH
sed -e 's/-O2 /-O2 -fPIC /g' -e 's/-O3 /-O3 -fPIC /g' $K/tools/build.sh > $K/tools/build_pic.sh
nice -n 10 env HIPCC=$RP/bin/hipcc ARCH=gfx1201 bash $K/tools/build_pic.sh $O/ktq > $O/ktq-build.log 2>&1 || { tail -n 20 $O/ktq-build.log; exit 1; }
g++ -O2 -fPIC -std=c++17 -fopenmp -ffp-contract=off -DLQ_EXL3V3_CARD=1 -I$K/src -I$K/ktqimport/common -c $H/ktq_shim.cpp -o $O/ktq/ktq_shim.o
hipcc -shared -fPIC -fopenmp $O/ktq/ktq_shim.o $O/ktq/lq_exl3v3.o $O/ktq/lq_exl3v3_gpu.o $O/ktq/ktq_decode.o $O/ktq/ktqi_decode.o $O/ktq/lq_exl3v3_qtf2_a*.o $O/ktq/lq_exl3v3_cpspd_a*.o -L$RP/lib -lhipblas -lhipsolver -Wl,-rpath,$RP/lib -o $O/libktqshim.so
echo BUILT
