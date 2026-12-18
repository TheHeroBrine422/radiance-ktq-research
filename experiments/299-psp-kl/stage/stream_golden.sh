#!/bin/bash
# stream_golden.sh -- box2's jc228 golden slice (calib part of the 27B bf16 reference; 3.3 GB, box2 forward ~3 MB/s) -> dad1 /data/w299/golden-jc228 (.part, renamed when complete)
BOX2="${BOX2:?set BOX2 to the ssh command for box2 (machine-specific, not in the repo)}"
DAD=/workspace/rad-local/bin/ssh-dad1.sh
$DAD 'rm -rf /data/w299/golden-jc228.part; mkdir -p /data/w299/golden-jc228.part'
$BOX2 'cd /hero/q27/queue/slices && tar cf - golden-jc228 jc228.jsonl' | $DAD 'tar xf - -C /data/w299/golden-jc228.part' && $DAD 'mv /data/w299/golden-jc228.part/golden-jc228 /data/w299/golden-jc228 && mv /data/w299/golden-jc228.part/jc228.jsonl /data/w299/ && rmdir /data/w299/golden-jc228.part' && echo golden done
