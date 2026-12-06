#!/bin/bash
# sync.sh -- push the worktree's code (tools/qad, tools/pipeline, tools/e3, tools/quantize, this experiment) to box2 /data/q27/w306/code
R=/workspace/forks/rad-exl3-mix-w306; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/306-alt-lr-probe/*.py experiments/306-alt-lr-probe/*.sh
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w306/code /data/q27/w306/logs /data/q27/w306/runs && cat > /data/q27/w306/code.tgz && tar -xzf /data/q27/w306/code.tgz -C /data/q27/w306/code' < $T/code.tgz
rm -rf $T
