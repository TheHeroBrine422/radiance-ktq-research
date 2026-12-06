#!/bin/bash
# w296 mkhome.sh FIX -- remote: home-FIX = home-base (full install of the base commit) with kernels/ktqi.so from build-FIX (a fix that touches
# the ktqi kernel plugin only; every other plugin is the base's).
. $(dirname "$0")/env.sh
F=$1; rm -rf $W/home-$F && cp -a $W/home-base $W/home-$F && cp $W/build-$F/radiance_home/kernels/ktqi.so $W/home-$F/kernels/ktqi.so && \
  md5sum $W/home-base/kernels/ktqi.so $W/home-$F/kernels/ktqi.so
