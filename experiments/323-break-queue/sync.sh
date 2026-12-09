#!/bin/bash
# sync.sh -- push the worktree's code (tools/qad, tools/pipeline, tools/e3, tools/quantize, experiments 316 + 323) to box2 /data/q27/w323/code; env323.sh + resume.sh to /data/q27/w323
R=/workspace/forks/radiance-ktq-research-w323; T=$(mktemp -d); cd $R
tar --exclude=__pycache__ --exclude='*.pyc' -czf $T/code.tgz tools/qad tools/pipeline tools/e3 tools/quantize experiments/316-ftr-family/*.py experiments/323-break-queue/*.py experiments/323-break-queue/*.sh
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w323/{code,logs,runs,queue,reads,halves,swj,mix} && cat > /data/q27/w323/code.tgz && tar -xzf /data/q27/w323/code.tgz -C /data/q27/w323/code && cp /data/q27/w323/code/experiments/323-break-queue/{env323.sh,resume.sh} /data/q27/w323/ && chmod +x /data/q27/w323/resume.sh' < $T/code.tgz
rm -rf $T
