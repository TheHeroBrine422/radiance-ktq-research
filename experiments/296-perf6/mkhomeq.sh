#!/bin/bash
# w296 mkhomeq.sh NAME BASE -- remote: home-NAME = home-BASE (a full install) with architectures/qwen35_ktq.so and qwen35moe_ktq.so
# from build-q-NAME (bq.sh: a change to the qwen35 plugins only).
. $(dirname "$0")/env.sh
N=$1; B=$2; Q=$RAMBUILD/w296/build-q-$N/radiance_home/architectures; [ -n "${RAMBUILD:-}" ] || Q=/dev/shm/build-root/w296/build-q-$N/radiance_home/architectures
rm -rf $W/home-$N && cp -a $W/home-$B $W/home-$N && for p in qwen35_ktq qwen35moe_ktq; do [ -f $Q/$p.so ] && [ -f $W/home-$B/architectures/$p.so ] && cp $Q/$p.so $W/home-$N/architectures/$p.so; done
md5sum $W/home-$B/architectures/qwen35_ktq.so $W/home-$N/architectures/qwen35_ktq.so
