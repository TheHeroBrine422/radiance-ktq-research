#!/bin/bash
# inst463.sh NAME (main|merged) -- box2: full oot install of src-ktq-NAME via its install.sh against sdk2120 -> home-NAME. ccache + RAM build tree.
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
. /data/q27/tools/build-env.sh
W=/hero/q27/w463; N=$1; cd $W/src-ktq-$N || exit 1
nice -n 5 ./install.sh --skip-tests --prefix $W/sdk2120 --home $W/home-$N --gpu-targets gfx1201 --jobs ${J:-14} --build-dir $RAMBUILD/w463-$N > $W/logs/inst-$N.log 2>&1
echo INSTALL_SH_RC=$? >> $W/logs/inst-$N.log
