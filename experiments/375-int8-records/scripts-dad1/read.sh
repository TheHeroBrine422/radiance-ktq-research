#!/bin/bash
# w375 read.sh TAG RAD [extra flags]: --kld-ref of jc228 (/data/w299/golden-jc228, scored positions: its gen mask) on dad1 card 0,
# bf16 KV, embedding ram; stock radiance v2.9.0 (w366 sdk290), RADIANCE_HOME = home (stock plugins + this branch's ktqi.so /
# qwen35_ktq.so) or $HOME_DIR. Output res/TAG.json(.rows) (.part, then renamed), log res/TAG.log.
set -u
W=/data/w375; t=$1; m=$2; shift 2
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib
ulimit -n 65536
mkdir -p $W/res; o=$W/res/$t
[ -f $o.json ] && { echo "have $o.json"; exit 0; }
rm -f $o.json.part $o.json.part.rows
B=/data/w366/sdk290/bin/radiance
$B --tp 1 --kv-cache-dtype bf16 --max-model-len 16448 --host-headroom-mib 4096 --model $m --max-num-seqs ${SEQS:-1} --embedding-placement ram \
   --kld-ref ${GOLD:-/data/w299/golden-jc228} --kld-out $o.json.part "$@" 2>&1 | tail -n +2 > $o.yaml
grep -q "^models:" $o.yaml || { echo "no YAML"; head $o.yaml; exit 2; }
start=$(date +%s)
flock /root/card0.lock env RADIANCE_HOME=$W/${HOME_DIR:-home} HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 timeout 5400 $B --config $o.yaml > $o.log 2>&1
rc=$?
echo "rc $rc seconds $(( $(date +%s) - start ))" >> $o.log
[ $rc = 0 ] && [ -f $o.json.part ] && mv $o.json.part.rows $o.json.rows && mv $o.json.part $o.json
echo "read $t rc $rc"
