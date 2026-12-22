#!/bin/bash
# sync.sh thor|colo: copy this folder to /data/work/w490/search
cd "$(dirname "$0")"; B=/workspace/rad-local/bin; [ "$1" = colo ] && S=$B/ssh-r640.sh || S=$B/ssh-thor.sh; tar cf - *.h *.cpp *.sh *.py 2>/dev/null | $S 'mkdir -p /data/work/w490/search && tar xf - -C /data/work/w490/search'
