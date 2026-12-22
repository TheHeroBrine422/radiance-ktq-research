#!/bin/bash
# w463 download (box2): public HF repo, curl -C - (restartable)
D=/hero/q27/w463/models/nemochonk-nano-95b; mkdir -p $D; cd $D
B=https://huggingface.co/keptn/nemochonk-nano-95B-a7b-preview-ktq/resolve/main
for f in README.md SHA256SUMS config.json nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad; do
  until curl -fL -C - --retry 5 -o $f.part $B/$f 2>>/hero/q27/w463/logs/dl.err; do sleep 5; done; mv $f.part $f
done
echo DL_DONE > /hero/q27/w463/logs/dl.done
