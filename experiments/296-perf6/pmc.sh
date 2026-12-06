#!/bin/bash
# w296 pmc.sh TAG BUILD "RATES" "MS" SHAPES [BENCH ARGS] -- remote: rocprofv3 counters of bench_twopass a8 launches (one shape set), per rate
# and M, two counter groups -> prof/TAG-K<rate>-M<M>-g<n>/
. $(dirname "$0")/env.sh
TAG=$1 B=$2 KS=$3 MS=$4 SH=$5; shift 5; cd $W; mkdir -p prof
G1="SQ_WAVES SQ_INSTS_VALU SQ_INSTS_TEX_LOAD SQ_INSTS_SALU SQ_WAIT_INST_ANY SQ_BUSY_CYCLES SQ_WAVE_CYCLES GRBM_GUI_ACTIVE"
G2="TCP_REQ TCP_REQ_MISS GL2C_HIT GL2C_MISS GL2C_EA_RDREQ TA_BUFFER_LOAD_WAVEFRONTS TA_TA_BUSY"
for k in $KS; do for M in $MS; do g=0; for G in "$G1" "$G2"; do g=$((g+1))
  d=prof/$TAG-K$k-M$M-g$g; [ -s $d/run_results.db ] && continue
  flock $LOCK rocprofv3 --pmc $G -d $d -o run -- build-$B/plugins/ktqi/bench_twopass build-$B/radiance_home/kernels/ktqi.so --rate $k --m $M \
    --modes a8 --cold --reps 20 --shapes $SH "$@" > $d.log 2>&1 || echo "FAIL $d"
done; done; done
echo PMC DONE
