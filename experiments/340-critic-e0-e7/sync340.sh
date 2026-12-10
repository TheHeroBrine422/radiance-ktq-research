#!/bin/bash
# sync340.sh -- push the worktree's code (sync326.sh's set + experiments/340) to box2 /data/q27/w340/code (GRID326_ROOT=/data/q27/w340 makes grid326 use it)
R=/workspace/forks/radiance-ktq-research-w340; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/316-ftr-family/*.py experiments/323-break-queue/*.py \
  experiments/323-break-queue/*.sh experiments/326-grid-ftr/*.py experiments/326-grid-ftr/*.json experiments/326-grid-ftr/*.sh experiments/340-critic-e0-e7/*.py experiments/340-critic-e0-e7/*.sh
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w340/code && cat > /data/q27/w340/code.tgz && tar -xzf /data/q27/w340/code.tgz -C /data/q27/w340/code' < $T/code.tgz
rm -rf $T
