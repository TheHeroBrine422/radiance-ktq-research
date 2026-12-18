#!/bin/bash
# q1.sh BUILD TAGS -- (dad1) in-pipeline quality: plain, exact psp, corridor psp (M 512, 2 rounds) on TAGS at the shipped K, no warm-up
cd /data/w390
B=$1; T=$2
WARM= bash code/eval390.sh $B plain $T ""
WARM= LQ_PSP_MODE=2 LQ_PSP_M=512 LQ_PSP_ROUNDS=2 LQ_PSP_STATS=1 bash code/eval390.sh $B c512r2 $T "" --psp
WARM= bash code/eval390.sh $B psp $T "" --psp
