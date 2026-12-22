#!/bin/bash
# box2: ktqi.so and its GPU tests, today's build and the 24- / 20-bit windows (the oracle has the same window)
source /data/q27/tools/build-env.sh; cd /hero/q27/w487; export PATH=/opt/rocm/bin:$PATH
for L in 16 24 20; do B=$RAMBUILD/w487-L$L; F="-DKTQI_LONG=$L"; [ $L = 16 ] && F=""
 nice cmake -S src -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/data/q27/w463/sdk2120 -DCMAKE_C_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" -DCMAKE_HIP_FLAGS="$F" > cfg$L.log 2>&1 || { echo CFGFAIL $L; exit 1; }
 nice cmake --build $B -j 12 --target ktqi ktqi_gpu_test test_twopass test_ks test_r16 test_aq test_moe ktqi_plan_test ktqi_twopass_host_test > bld$L.log 2>&1 || echo BUILDFAIL $L
 mkdir -p t$L; find $B \( -name 'ktqi.so' -o -name 'ktqi_gpu_test' -o -name 'test_*' \) -type f -exec cp {} t$L/ \; ; ls t$L; done; echo BX_DONE
