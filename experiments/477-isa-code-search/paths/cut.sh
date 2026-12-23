#!/bin/bash
# cut.sh PID: stop the scale sweep after 2^16 paths (2^18 is not needed: L20 loses at most .0015 bit at 2^16); hi490.py then starts by itself
cd /data/work/w490/paths; while ! grep -q "scale K 4 2^16 pkb" last.log; do kill -0 $1 2> /dev/null || exit 0; sleep 2; done; kill $1; echo "SCALE SWEEP CUT AT 2^16" >> last.log
