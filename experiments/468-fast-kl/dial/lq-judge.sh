#!/bin/bash
# lq-judge.sh (labq step, resumable): per-position KL of the loop's judge table on J's tool-call and agentic documents (armsj481.py)
. /hero/q27/w481/code/env481.sh; export BUDGET=1380; [ -e ts/arms-judge.json ] || python3 code/armsj481.py || exit 1
python3 -W ignore code/pos481.py ts/arms-judge.json ts/Jall.jsonl ts/pos/judge || exit $?
touch ts/pos/judge/DONE
