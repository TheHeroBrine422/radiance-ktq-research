#!/bin/bash
# w463: build + install stock radiance v2.12.0 (gfx1201 only, tests off) -> /hero/q27/w463/sdk2120. Restartable.
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
. /data/q27/tools/build-env.sh
W=/hero/q27/w463; S=$W/src-rad; B=$W/build-rad; P=$W/sdk2120
cd $W || exit 1
[ -f $B/build.ninja ] || { cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF \
  -DCMAKE_INSTALL_PREFIX=$P > $W/logs/conf-rad.log 2>&1; echo CONF_RC=$?; }
nice -n 5 cmake --build $B -j${J:-14} > $W/logs/build-rad.log 2>&1; echo BUILD_RC=$?
cmake --install $B > $W/logs/install-rad.log 2>&1; echo INSTALL_RC=$?
