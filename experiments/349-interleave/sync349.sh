#!/bin/bash
# sync349.sh -- push the worktree's code (tools/qad, tools/pipeline, tools/e3, tools/quantize, experiments 316 / 323 / 326 / 343 / 345 / 347 / 349) to box2 /data/q27/w349/code
R=/workspace/forks/radiance-ktq-research-w349; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/316-ftr-family/*.py experiments/323-break-queue/*.py \
  experiments/323-break-queue/*.sh experiments/326-grid-ftr/*.py experiments/326-grid-ftr/*.json experiments/326-grid-ftr/*.sh experiments/343-ftr-long-context/*.py experiments/343-ftr-long-context/*.sh \
  experiments/343-ftr-long-context/*.json experiments/345-critic2/*.py experiments/345-critic2/*.sh experiments/345-critic2/*.json experiments/347-ftr-guards/*.py experiments/347-ftr-guards/*.sh \
  experiments/349-interleave/*.py experiments/349-interleave/*.sh experiments/349-interleave/*.json corpora/pickers/golden_pick.py
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w349/code /data/q27/w349/in /data/q27/w349/ana && cat > /data/q27/w349/code.tgz && tar -xzf /data/q27/w349/code.tgz -C /data/q27/w349/code' < $T/code.tgz
rm -rf $T
