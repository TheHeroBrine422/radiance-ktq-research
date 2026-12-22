#!/bin/bash
# lock463.sh -- hold card2 + card3 locks for the whole w463 run (pid in res/lock.pid; kill it to release)
exec 7>/data/q27/locks/card2.lock 8>/data/q27/locks/card3.lock
flock -n 7 && flock -n 8 || { echo LOCKED_BY_OTHER; exit 1; }
echo $$ > /hero/q27/w463/res/lock.pid; echo HELD; exec sleep 28800
