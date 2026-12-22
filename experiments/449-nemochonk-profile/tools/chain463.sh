#!/bin/bash
# chain463.sh -- after ovl463.sh: KL smoke, then the kernel traces of the merged build (restartable; caller holds the locks)
set -u
W=/hero/q27/w463; T=$W/tools; R=$W/res
while ! grep -q OVL_DONE $R/ovl.log 2>/dev/null; do sleep 10; done
$T/kl463.sh
$T/trace463.sh dec1-on merged on dec:1
$T/trace463.sh dec8-on merged on dec:8
$T/trace463.sh pf8k merged on pf:8192
$T/trace463.sh dec1-off merged off dec:1
$T/trace463.sh dec8-off merged off dec:8
echo CHAIN_DONE
