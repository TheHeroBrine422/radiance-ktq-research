#!/bin/bash
# fetch.sh ARM... -- copy the small result files of arms (judge / train / fixed jsonl, logs, rq results) from box2 into data/w306/runs/ARM (cd to the worktree root first)
for a in "$@"; do
  mkdir -p data/w306/runs/$a
  ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=30 -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1 \
    "cd /data/q27/w306/runs/$a && tar -cf - judge.jsonl train.jsonl fixed.jsonl stdout.log rq/result.json rq-eval/eval.json 2>/dev/null" | tar -xf - -C data/w306/runs/$a
done
