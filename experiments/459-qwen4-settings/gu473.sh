#!/bin/bash
# gu473.sh K VAR(sign0|base1|sign1) LAYERS -- labq step (one card): gu473.py for one rate and variant; ends early with 75 when asked to yield.
W=/hero/q27/w473; K=$1 V=$2; S=${V: -1}; M=off; [ ${V%?} = sign ] && M=sign
export LD_LIBRARY_PATH=/opt/rocm/lib OMP_NUM_THREADS=8 OMP_WAIT_POLICY=passive KS=$K SEED=$S KTQ_SUH=$M SHIM=$W/lib/libktqshim-suh.so
exec nice -n 5 /data/q27/venv/bin/python $W/code/gu473.py /hero/q27/w387/ckpt-q4 $W/cap $W/enc/var-$V $3
