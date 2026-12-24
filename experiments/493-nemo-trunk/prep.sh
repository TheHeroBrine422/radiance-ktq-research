#!/bin/bash
# prep.sh -- (box2, CPU) the slice: the first 240 documents of w465's shuffled KL set, and w465's native reference cut to them
set -eu
W=/hero/q27/w509; S=/hero/q27/w465; mkdir -p $W/kl
[ -e $W/kl/ref240/kld.json ] || { rm -rf $W/kl/ref240.part; python3 -I $W/code/subref.py $S/kl/ref $W/kl/ref240.part 240 > $W/kl/subref.log; mv $W/kl/ref240.part $W/kl/ref240; }
head -n 240 $S/corpus/kl.jsonl > $W/kl/kl240.jsonl; head -n 240 $S/corpus/kl.meta.jsonl > $W/kl/kl240.meta.jsonl
cp $S/tok/tokenizer.json $W/kl/tokenizer.json
