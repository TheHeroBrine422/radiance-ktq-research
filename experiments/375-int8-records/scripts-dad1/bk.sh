#!/bin/bash
# bk.sh [targets...]: build (nice, 12 jobs)
export PATH=/opt/rocm/bin:$PATH
cd /data/w375
nice cmake --build build -j 12 ${1:+--target "$@"} > bk.log 2>&1 && echo BUILT || { echo BUILDFAIL; grep -m 20 -B2 -A6 "error" bk.log; }
