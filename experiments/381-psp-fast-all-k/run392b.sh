#!/bin/bash
# run392b.sh BUILD STAGE... -- (dad1) w392 bench stages (restartable through eval392.sh's skip; labels get the build as suffix):
#   selftest  exl3v3_tool psp -> logs/selftest-BUILD.log
#   hi   K 5,5.5,6,6.5,7 on L3k,L39o,L10gate: plain (warm), corridor M 512 / 256 / 128 x rounds 2 / 1 (warm), exact psp
#   lo   K 1.25,1.5,1.75 on L3k,L39o,L20out: plain (warm), corridor M 512 / 256 x rounds 2, 512 x 1 (warm), exact psp
set -u
cd /data/w392; B=$1; shift
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
arms() {   # TAGS K ARMS...
  local T=$1 K=$2; shift 2
  bash code/eval392.sh $B plain $T $K --warm
  for a in "$@"; do set -- ${a/r/ }
    LQ_PSP_STATS=1 bash code/eval392.sh $B c${1}r$2-$B $T $K --psp-mode 2 --psp-members $1 --psp-rounds $2 --warm
  done
  bash code/eval392.sh $B psp $T $K --psp
}
for S in "$@"; do case $S in
  selftest) L=logs/selftest-$B.log
    [ -s $L ] || { flock /root/card0.lock build-$B/exl3v3_tool psp > $L.part 2>&1; echo "rc=$?" >> $L.part; mv $L.part $L; }
    tail -n 2 $L;;
  hi) arms L3k,L39o,L10gate 5,5.5,6,6.5,7 512r2 256r2 128r2 512r1 256r1 128r1;;
  lo) arms L3k,L39o,L20out 1.25,1.5,1.75 512r2 256r2 512r1;;
esac; done
echo "RUN392B $B $* DONE"
