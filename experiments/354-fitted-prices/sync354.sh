#!/bin/bash
# sync354.sh (VM, w354) -- push the w354 worktree's tools/ + experiments 313 / 323 / 343 / 354 and data/w354/cand to box2 /data/q27/w354/code (and /data/q27/w354/cand)
set -eu
cd "$(dirname "$0")/../.."
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1"
tar czf - --exclude=__pycache__ tools experiments/313-f2s-allocation experiments/323-break-queue experiments/343-ftr-long-context experiments/354-fitted-prices | $SSH 'mkdir -p /data/q27/w354/code && tar xzf - -C /data/q27/w354/code'
tar czf - -C data/w354 cand maps | $SSH 'mkdir -p /data/q27/w354 && tar xzf - -C /data/q27/w354'
echo synced
