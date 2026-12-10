#!/bin/bash
# w316 resume.sh: start sched316 if not running (idempotent; /data/q27/resume-queues.sh runs it after a box2 reboot). STOP present = do nothing.
[ -e /data/q27/w316/STOP ] && { echo "w316 STOP present"; exit 0; }
pgrep -f "[s]ched316.py jobs.txt" > /dev/null && { echo "w316 already running"; exit 0; }
cd /data/q27/w316 && set -a && . ./env316.sh && set +a && setsid nohup /data/q27/venv/bin/python code/experiments/316-ftr-family/sched316.py jobs.txt --cards 0,1,2,3 >> logs/sched.log 2>&1 < /dev/null &
echo "w316 started"
