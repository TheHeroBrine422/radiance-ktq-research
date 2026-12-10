#!/bin/bash
# sync339.sh -- push this folder's scripts to box2 /data/q27/w339/code
R=/workspace/forks/radiance-ktq-research-w339/experiments/339-grid-reversal
tar -C $R --exclude=raw -cz . | ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  'mkdir -p /data/q27/w339/code && tar -xz -C /data/q27/w339/code'
