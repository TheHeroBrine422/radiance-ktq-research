#!/bin/bash
# pass365.sh OUTDIR KEY K SEEDOFF THREADS [TAB_IN [TAB_OUT]] -- one quantizer pass of one tensor (restartable: the .ok marker is written last).
# No TAB_IN = mad (control arm). OUTDIR/<...>/ holds log.jsonl, wq/<key>.rowerr.npz (the per-row errors the analysis reads) etc.
O=$1; key=$2; K=$3; so=$4; T=$5; export TAB_IN=$6 TAB_OUT=$7
[ -z "$TAB_IN" ] && unset TAB_IN; [ -z "$TAB_OUT" ] && unset TAB_OUT
source /data/work/w361/env361.sh; W=/data/work/w365; export W361_SRC=/data/work/w361/src
mkdir -p $O/ok $O/logs
[ -e $O/ok/$key ] && exit 0
echo "$(date +%T) start $O $key K=$K seed+$so tab_in=${TAB_IN:-mad}" >> $O/../lane.log
OMP_NUM_THREADS=$T python3 $W/src/365-per-tensor-tables/run365.py quant --keys $key -K $K --seed-offset $so --ckpt $MODEL --hess $HESS --hout $HOUT -o $O --device cpu --save-wq \
   --set quant.tile_cd.enable=false > $O/logs/$(echo $key | sed 's/.*layers.//').log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -e $O/wq/$key.rowerr.npz ] && { [ -z "$TAB_OUT" ] || [ -e "$TAB_OUT" ]; }; then touch $O/ok/$key; echo "$(date +%T) done $O $key" >> $O/../lane.log
else echo "$(date +%T) FAILED rc=$rc $O $key" >> $O/../lane.log; exit 1; fi
