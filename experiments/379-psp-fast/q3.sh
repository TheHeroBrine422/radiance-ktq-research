#!/bin/bash
# q3.sh BUILD -- (dad1; after q2) timing + quality with the final build, warm (the first rate run once before it is timed):
# plain and the corridor (--psp-mode 2, 512 members, 2 rounds) on the 13 tensors at the shipped K; then K 2 / 3.375 / 4 on
# L3k, L39o, L10z: plain, corridor (warm) and exact psp (no warm-up).
cd /data/w390
B=$1; T=L3q,L3k,L7v,L39o,L10qkv,L10z,L20out,L10gate,L10up,L10down,L50down,L50gate,L35q
while ! grep -q "Q2 DONE" logs/q2.log; do sleep 20; done
bash code/eval390.sh $B w-plain $T ""
bash code/eval390.sh $B w-fast $T "" --psp-mode 2
for K in 2 3.375 4; do
  bash code/eval390.sh $B w-plain L3k,L39o,L10z $K
  bash code/eval390.sh $B w-fast L3k,L39o,L10z $K --psp-mode 2
  WARM= bash code/eval390.sh $B psp L3k,L39o,L10z $K --psp
done
WARM= bash code/eval390.sh $B fast3 $T "" --psp-mode 2 --psp-rounds 3
echo Q3 DONE
