#!/bin/bash
# w328 (dad1): patched radiance 2.7.0 (manifest + kld series) for gfx1201, tests ON -> /data/w328/sdk270p
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib
W=/data/w328; S=$W/src-radiance; B=$W/build-radiance; P=$W/sdk270p
[ -f $B/build.ninja ] || { cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=ON -DCMAKE_INSTALL_PREFIX=$P > $W/logs/conf-radiance.log 2>&1; echo CONF_RC=$?; }
nice -n 5 cmake --build $B -j12 > $W/logs/build-radiance.log 2>&1; echo BUILD_RC=$?
cmake --install $B > $W/logs/install-radiance.log 2>&1; echo INSTALL_RC=$?
