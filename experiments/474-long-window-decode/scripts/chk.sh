#!/bin/bash
# chk.sh out "variant specs" K [paths]
cd /data/w487; a=(); for s in $2; do a+=(--v "$s"); done
flock /root/card0.lock timeout 600 env HIP_VISIBLE_DEVICES=0 W487_NEG_=$NEG ${NEG:+W487_NEG=1} v/bench check "${a[@]}" --K $3 ${4:+--paths $4} > $1.part 2>&1; echo "EXIT $?" >> $1.part; mv $1.part $1
