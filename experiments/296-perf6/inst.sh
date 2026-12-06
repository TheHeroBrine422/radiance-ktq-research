#!/bin/bash
# w296 inst.sh NAME -- remote: full oot install (all plugins) of src-NAME via the repo's install.sh against stock radiance 2.6.0 -> RADIANCE_HOME
# $W/home-NAME (w286's inst.sh). Log logs/inst-NAME.log (last line INSTALL_SH_RC=). A fix that touches ktqi only gets home-FIX = home-base with
# kernels/ktqi.so from build-FIX (mkhome.sh).
. $(dirname "$0")/env.sh
N=$1; cd $W/src-$N || exit 1
# w296: ccache + the install build tree in RAM (user 12-06): $W/ibuild-N -> $RAMBUILD/w296/ibuild-N
. /data/q27/tools/build-env.sh; mkdir -p $RAMBUILD/w296/ibuild-$N; [ -L $W/ibuild-$N ] || { rm -rf $W/ibuild-$N; ln -s $RAMBUILD/w296/ibuild-$N $W/ibuild-$N; }
nice -n 5 ./install.sh --prefix $SDK --home $W/home-$N --gpu-targets gfx1201 --jobs ${J:-14} --build-dir $W/ibuild-$N > $W/logs/inst-$N.log 2>&1
echo INSTALL_SH_RC=$? >> $W/logs/inst-$N.log
