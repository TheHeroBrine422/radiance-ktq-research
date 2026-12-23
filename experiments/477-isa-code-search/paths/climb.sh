#!/bin/bash
# climb.sh NP K|L20:K ...: constants of the plain n8 form (PLAIN=1: what the kernel takes as it is) by the fast score, per window and rate -> c/L<L>_K<K>.txt (score, restart, name, program), restartable.
# The four sign forms: nibbles of the state / weights unsigned or signed. L22 / L24 start from the best L20 codes as well.
cd /data/work/w490/paths; NP=$1; export PLAIN=1; mkdir -p c; Z=2,0,0,0,15,0,0,0/
forms() { for o in 63,1,0 64,1,0 65,1,0 65,0,1; do echo "f	$Z$o,0,0,0,2,2,2,1234567,89abcdef,0/28,0,3,0,0,0,2,2,2,363525,0,2208ef92"; done; }
one() { L=$1; K=$2; rs=$3; it=$4; o=c/L${L}_K$K.txt; [ -s $o ] && return; ./isearch_p climb K=$K L=$L np=$NP rs=$rs it=$it rd=3000 top=3 seed=$((L * 100)) < <(forms; [ $L -gt 20 ] && for k in $K 3; do [ -s c/L20_K$k.txt ] && sort -g c/L20_K$k.txt | head -6; done) > $o.part && mv $o.part $o; echo "climb L $L K $K $(date +%H:%M)"; }
K3() { one 20 $1 12 1000; one 22 $1 6 700; one 24 $1 2 350; }   # all three windows of a rate
shift; for a in "$@"; do case $a in L20:*) one 20 ${a#L20:} 12 1000;; *) K3 $a;; esac; done
