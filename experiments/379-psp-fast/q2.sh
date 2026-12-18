#!/bin/bash
# q2.sh BUILD -- (dad1) the 13-tensor bench at the shipped K, no warm-up: plain, the corridor (M 512, 2 rounds / 1 round; tuned kernels),
# mode 1 (plain start + psp pinned pass), then exact psp (slow, last). Outputs /data/w390/runs/LABEL/TAG/tool.kK.jsonl
cd /data/w390
B=$1; T=L3q,L3k,L7v,L39o,L10qkv,L10z,L20out,L10gate,L10up,L10down,L50down,L50gate,L35q
WARM= bash code/eval390.sh $B plain $T ""
WARM= LQ_PSP_MODE=2 LQ_PSP_M=512 LQ_PSP_ROUNDS=2 LQ_PSP_STATS=1 bash code/eval390.sh $B t512r2 $T "" --psp
WARM= LQ_PSP_MODE=2 LQ_PSP_M=512 LQ_PSP_ROUNDS=1 LQ_PSP_STATS=1 bash code/eval390.sh $B t512r1 $T "" --psp
WARM= LQ_PSP_MODE=2 LQ_PSP_M=256 LQ_PSP_ROUNDS=2 LQ_PSP_STATS=1 bash code/eval390.sh $B t256r2 $T "" --psp
WARM= bash code/eval390.sh $B psp $T "" --psp
WARM= LQ_PSP_MODE=1 bash code/eval390.sh $B m1 $T "" --psp
echo Q2 DONE
