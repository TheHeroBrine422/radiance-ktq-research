#!/bin/bash
# sync364.sh (VM, w364) -- push quantmix327 / link354 / the 364 scripts and the candidate KTSVs + design mixes to box2 /data/q27/w364
set -eu
cd "$(dirname "$0")/../.."
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1"
tar czf - --exclude=__pycache__ experiments/313-f2s-allocation/quantmix327.py experiments/354-fitted-prices/link354.py experiments/364-price-model | $SSH 'mkdir -p /data/q27/w364/code && tar xzf - -C /data/q27/w364/code'
mkdir -p /tmp/w364cand && cp data/w364/inputs/cand-2.50m_full_K.tsv data/w364/inputs/cand-2.50p_full_K.tsv /tmp/w364cand/
tar czf - -C /tmp/w364cand . | $SSH 'mkdir -p /data/q27/w364/cand && tar xzf - -C /data/q27/w364/cand'
tar czf - -C data/w364 design | $SSH 'mkdir -p /data/q27/w364 && tar xzf - -C /data/q27/w364'
echo synced
