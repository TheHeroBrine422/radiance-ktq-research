#!/bin/bash
# sync.sh -- push the worktree's code (tools/qad, tools/pipeline, tools/e3, tools/quantize, this experiment) to box2 /data/q27/w298/code
R=/workspace/forks/rad-exl3-mix-w298; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/298-alt-27b/*.py experiments/298-alt-27b/*.sh
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w298/code /data/q27/w298/logs /data/q27/w298/runs && cat > /data/q27/w298/code.tgz && tar -xzf /data/q27/w298/code.tgz -C /data/q27/w298/code' < $T/code.tgz
rm -rf $T
