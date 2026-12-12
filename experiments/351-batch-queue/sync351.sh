#!/bin/bash
# sync351.sh -- push the worktree's code (sync349.sh's list + experiments/351-batch-queue) to box2 /data/q27/w351/code; then touch code/READY (the queue's gate)
R=/workspace/forks/radiance-ktq-research-w351; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/316-ftr-family/*.py experiments/323-break-queue/*.py \
  experiments/323-break-queue/*.sh experiments/326-grid-ftr/*.py experiments/326-grid-ftr/*.json experiments/326-grid-ftr/*.sh experiments/343-ftr-long-context/*.py experiments/343-ftr-long-context/*.sh \
  experiments/343-ftr-long-context/*.json experiments/345-critic2/*.py experiments/345-critic2/*.sh experiments/345-critic2/*.json experiments/347-ftr-guards/*.py experiments/347-ftr-guards/*.sh \
  experiments/349-interleave/*.py experiments/349-interleave/*.sh experiments/349-interleave/*.json experiments/351-batch-queue/*.py experiments/351-batch-queue/*.sh \
  experiments/351-batch-queue/RULES.md corpora/pickers/golden_pick.py
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w351/code /data/q27/w351/ana && cat > /data/q27/w351/code.tgz && tar -xzf /data/q27/w351/code.tgz -C /data/q27/w351/code && cp /data/q27/w351/code/experiments/351-batch-queue/RULES.md /data/q27/w351/RULES.md && touch /data/q27/w351/code/READY' < $T/code.tgz
rm -rf $T
