#!/bin/bash
# sync348.sh -- push the worktree's code (as sync345.sh + experiments/348) to box2 /data/q27/w348/code
R=/workspace/forks/radiance-ktq-research-w348; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/316-ftr-family/*.py experiments/323-break-queue/*.py \
  experiments/323-break-queue/*.sh experiments/326-grid-ftr/*.py experiments/326-grid-ftr/*.json experiments/326-grid-ftr/*.sh experiments/343-ftr-long-context/*.py experiments/343-ftr-long-context/*.sh \
  experiments/343-ftr-long-context/*.json experiments/345-critic2/*.py experiments/345-critic2/*.sh experiments/345-critic2/*.json experiments/345-critic2/*.txt \
  experiments/348-a8b-4card/*.py experiments/348-a8b-4card/*.sh corpora/pickers/golden_pick.py
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w348/code && cat > /data/q27/w348/code.tgz && tar -xzf /data/q27/w348/code.tgz -C /data/q27/w348/code' < $T/code.tgz
rm -rf $T
