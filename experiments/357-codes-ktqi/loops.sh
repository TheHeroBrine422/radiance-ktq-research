#!/bin/bash
# w366: hot-loop instruction classes per code (GEMV T1 / T8 KS, nt decode PREP KS) at K2 / K2.5 / K3 / K4
cd /data/w366
I=radiance-src/libr4d/isa
export BUILD=build-k/plugins/ktqi/CMakeFiles/bench_codes366.dir ROCM=/opt/rocm ISA_OUT=/data/w366/isa/tmp
declare -A P
P[mad2]=7RateIntILi2ELi0E; P[mad2.5]=8RateFracILi0ELi0ELb1E; P[mad3]=7RateIntILi3ELi0E; P[mad4]=7RateIntILi4ELi0E
P[l242]=10RateIntL24ILi2E; P[l242.5]=11RateFracL24ILi40E; P[l243]=10RateIntL24ILi3E; P[l244]=10RateIntL24ILi4E
P[lut2]=8RatePairILi4E10CodeLut366; P[lut2.5]=8RatePairILi5E10CodeLut366; P[lut3]=8RatePairILi6E10CodeLut366; P[lut4]=8RatePairILi8E10CodeLut366
P[w22]=8RatePairILi4E10CodeW2_366; P[w22.5]=8RatePairILi5E10CodeW2_366; P[w23]=8RatePairILi6E10CodeW2_366; P[w24]=8RatePairILi8E10CodeW2_366
for K in 2 2.5 3 4; do for c in mad l24 lut w2; do
  pol=${P[$c$K]}
  for TT in 1 8; do
    sh $I/dis.sh bench_codes366 "ktqi_mad_gemv_kernelI${pol}" > /dev/null 2>&1
    # one.s holds every instantiation matching; narrow by TT/KS/unchained
    awk -v pat="${pol}ELi2ELi${TT}ELb1E12R4dUnchained" "/^[0-9a-f]+ <.*>:\$/ { if (\$2 !~ /^<L[0-9]+>:\$/) ink = (index(\$0, pat) > 0) } ink { print }" $ISA_OUT/bench_codes366.all.s > $ISA_OUT/one.s
    r=$(sh $I/loop.sh v_dot4 2>&1 | awk "/^loop/{n=\$3} /valu/{v=\$2} /ds_load/{d=\$2} /other/{o=\$2} /TOTAL/{t=\$2} / v_dot4/{s=\$2} END{print n, v, s, d+0, o+0, t}")
    echo "gemv T$TT K$K $c: loop_insts valu dot4 ds_load other(buffer) total = $r"
  done
  awk -v pat="${pol}ELi2ELi1ELb1ELi1ELb1ELb0E12R4dUnchainedLb0E" "/^[0-9a-f]+ <.*>:\$/ { if (\$2 !~ /^<L[0-9]+>:\$/) ink = (index(\$0, pat) > 0) } ink { print }" $ISA_OUT/bench_codes366.all.s > $ISA_OUT/one.s
  r=$(sh $I/loop.sh v_wmma 2>&1 | awk "/^loop/{n=\$3} /valu/{v=\$2} /ds_load/{d=\$2} /other/{o=\$2} /TOTAL/{t=\$2} / v_wmma/{s=\$2} END{print n, v, s, d+0, o+0, t}")
  echo "nt   T16 K$K $c: loop_insts valu wmma ds_load other(buffer) total = $r"
done; done
