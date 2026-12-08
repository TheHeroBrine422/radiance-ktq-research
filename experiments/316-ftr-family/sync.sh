#!/bin/bash
# sync.sh -- push the worktree's code (tools/qad, tools/pipeline, tools/e3, tools/quantize, this experiment) to box2 /data/q27/w316/code
R=/workspace/forks/radiance-ktq-research-w316; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/316-ftr-family/*.py experiments/316-ftr-family/*.sh
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w316/code /data/q27/w316/logs /data/q27/w316/runs /data/q27/w316/queue /data/q27/w316/reads /data/q27/w316/halves && cat > /data/q27/w316/code.tgz && tar -xzf /data/q27/w316/code.tgz -C /data/q27/w316/code' < $T/code.tgz
rm -rf $T
