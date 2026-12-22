#!/bin/bash
# today's flags: are the branch's device code objects keptn main's?
source /data/q27/tools/build-env.sh; cd /hero/q27/w487; export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH; until grep -q BX_DONE bx.log; do sleep 3; done
B=$RAMBUILD/w487-main; nice cmake -S src-main -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/data/q27/w463/sdk2120 > cfgm.log 2>&1; nice cmake --build $B -j 12 --target ktqi > bldm.log 2>&1 || echo BUILDFAIL
co() { llvm-objcopy --dump-section .hip_fatbin=/tmp/w487.fb $1 2>/dev/null; t=$(clang-offload-bundler --list --type=o --input=/tmp/w487.fb | grep gfx1201); clang-offload-bundler --unbundle --type=o --input=/tmp/w487.fb --targets=$t --output=/tmp/w487.co; llvm-objcopy -O binary --only-section=.text /tmp/w487.co /tmp/w487.txt; md5sum < /tmp/w487.txt; md5sum < /tmp/w487.co; }
for o in $(cd $B/plugins/ktqi/CMakeFiles/ktqi.dir && ls *.hip.o); do a=$(co $B/plugins/ktqi/CMakeFiles/ktqi.dir/$o | tr -d '\n'); b=$(co $RAMBUILD/w487-L16/plugins/ktqi/CMakeFiles/ktqi.dir/$o | tr -d '\n'); [ "$a" = "$b" ] && echo "SAME $o" || echo "DIFF $o $a | $b"; done; echo IDENT_DONE
