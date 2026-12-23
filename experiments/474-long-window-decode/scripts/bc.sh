#!/bin/bash
cd /hero/q27/w487/c; [ -d v ] || mkdir -p v log
sed -e 's#/hero/q27/w487/b#/hero/q27/w487/c#; s#\.\./src2#../src3#g' ../b/build.sh > build.sh; sed 's#/hero/q27/w487/b#/hero/q27/w487/c#' ../b/chk.sh > chk.sh; chmod +x *.sh; cp ../b/agg.py .
N="-DKTQI_PKB=3 -DKTQI_LONG=20"; M="-DKTQI_LONG=20"
nice ./build.sh mad "" mad20 "$M" mad20r "$M -DKTQI_RING=1 -DKTQI_RING_N=8" mad20i8 "$M -DKTQI_RING=3" mad20i4 "$M -DKTQI_RING=3 -DKTQI_RING_N=4" mad20i2 "$M -DKTQI_RING=3 -DKTQI_RING_N=2" n8 "$N" n8r "$N -DKTQI_RING=1 -DKTQI_RING_N=8" n8i8 "$N -DKTQI_RING=3" mad24i8 "-DKTQI_LONG=24 -DKTQI_RING=3" > build.out 2>&1
