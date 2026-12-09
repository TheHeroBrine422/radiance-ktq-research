#!/bin/bash
# w323 resume.sh: start sched323 if not running (idempotent; /data/q27/resume-queues.sh runs it after a box2 reboot). STOP present = do nothing.
[ -e /data/q27/w323/STOP ] && { echo "w323 STOP present"; exit 0; }
pgrep -f "[s]ched323.py jobs323.txt" > /dev/null && { echo "w323 already running"; exit 0; }
cd /data/q27/w323 && set -a && . ./env323.sh && set +a && setsid nohup /data/q27/venv/bin/python code/experiments/323-break-queue/sched323.py jobs323.txt --cards 0,1,2,3 >> logs/sched.log 2>&1 < /dev/null &
echo "w323 started"
