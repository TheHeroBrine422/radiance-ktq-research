#!/bin/bash
# stop463.sh TAG -- SIGTERM the server of res/TAG.pid (only that PID), wait up to 120 s for exit and for the card VRAM to drain
R=/hero/q27/w463/res; P=$(cat $R/$1.pid 2>/dev/null) || exit 0
kill -TERM $P 2>/dev/null; for i in $(seq 1 120); do kill -0 $P 2>/dev/null || break; sleep 1; done
kill -0 $P 2>/dev/null && { kill -KILL $P; echo "$1: needed SIGKILL"; }
sleep 3; echo "$1 stopped"
