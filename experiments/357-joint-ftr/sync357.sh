#!/bin/bash
# sync357.sh -- push the worktree's code (sync351.sh's list + 351 / 357) to box2 /data/q27/w357/code; then touch code/READY (the queue's gate)
R=/workspace/forks/radiance-ktq-research-w357; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/316-ftr-family/*.py experiments/323-break-queue/*.py \
  experiments/323-break-queue/*.sh experiments/326-grid-ftr/*.py experiments/343-ftr-long-context/*.py experiments/343-ftr-long-context/*.sh \
  experiments/345-critic2/*.py experiments/347-ftr-guards/*.py experiments/349-interleave/*.py experiments/350-bnoise-sketch/*.py experiments/351-batch-queue/*.py \
  experiments/357-joint-ftr/*.py experiments/357-joint-ftr/*.sh experiments/357-joint-ftr/RULES.md
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w357/code /data/q27/w357/ana && cat > /data/q27/w357/code.tgz && tar -xzf /data/q27/w357/code.tgz -C /data/q27/w357/code && cp /data/q27/w357/code/experiments/357-joint-ftr/RULES.md /data/q27/w357/RULES.md && touch /data/q27/w357/code/READY' < $T/code.tgz
rm -rf $T
