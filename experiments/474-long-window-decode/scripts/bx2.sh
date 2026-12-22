#!/bin/bash
source /data/q27/tools/build-env.sh; cd /hero/q27/w487; export PATH=/opt/rocm/bin:$PATH; until grep -q IDENT_DONE ident.log; do sleep 3; done
b() { B=$RAMBUILD/w487-$1; nice cmake -S src2 -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/data/q27/w463/sdk2120 -DCMAKE_C_FLAGS="$2" -DCMAKE_CXX_FLAGS="$2" -DCMAKE_HIP_FLAGS="$2" > cfg$1.log 2>&1
 nice cmake --build $B -j 12 --target ktqi ktqi_gpu_test test_twopass test_ks test_r16 test_aq test_moe > bld$1.log 2>&1 || echo BUILDFAIL $1
 mkdir -p t$1; find $B \( -name 'ktqi.so' -o -name 'ktqi_gpu_test' -o -name 'test_*' \) -type f -exec cp {} t$1/ \; ; ls t$1 | wc -l; rm -rf $B; }
b R24 "-DKTQI_LONG=24 -DKTQI_RING=1 -DKTQI_RING_N=8"; b R20 "-DKTQI_LONG=20 -DKTQI_RING=1 -DKTQI_RING_N=4"; echo BX2_DONE
