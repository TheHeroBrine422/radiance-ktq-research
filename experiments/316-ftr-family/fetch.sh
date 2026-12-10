#!/bin/bash
# fetch.sh -- copy the small result files of w316 from box2 into data/w316/ (cd to the worktree root first): reads (eval-*.json), requant results, trainer logs (stdout.log, train.jsonl, fixed.jsonl), zero checks
mkdir -p data/w316/reads
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=30 -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 \
  "cd /data/q27/w316 && (ls -d reads/*/eval-*.json runs/*/rq/result.json runs/*/stdout.log runs/*/train.jsonl runs/*/fixed.jsonl zero/*/result.json logs/sched.log 2>/dev/null | tar -cf - -T -)" | tar -xf - -C data/w316
# flatten the reads / results to the names analyze316.py expects: reads/<TAG>-<MODE>/eval-<pool>.json stays; runs/<TAG>/rq/result.json -> reads/<TAG>-rq-result.json
for f in data/w316/runs/*/rq/result.json; do [ -e "$f" ] || continue; t=$(echo $f | cut -d/ -f4); cp $f data/w316/reads/$t-rq-result.json; done
