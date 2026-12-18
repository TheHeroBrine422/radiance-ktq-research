#!/bin/bash
# box2392.sh BUILD STAGE -- (box2, one w323 queue line W392-*; the scheduler holds card $CARD) w392 card stages; each writes
# /data/q27/w392/done/STAGE-BUILD when finished (restartable: tool runs skip finished outputs, labels as on dad1).
#   st    exl3v3_tool psp (every default rate, K 1..7) -> logs/selftest-BUILD-box2.log
#   hiA   K 5,5.5,6,6.5,7 on L3k,L39o,L10gate: plain (warm), corridor M 512 / 256 / 128, 2 rounds (warm)
#   hiB   the same tensors: corridor M 512 / 256 / 128, 1 round (warm), exact psp
#   loA   K 1.25,1.5,1.75 on L3k,L39o,L20out: plain (warm), corridor 512r2 / 256r2 / 512r1 (warm), exact psp on L3k
#   loB   exact psp on L39o;  loC  exact psp on L20out
#   fin   the final head: selftest + byte checks vs build-base (97f4277) -> logs/{selftest,bc}-BUILD-box2.log
set -u
B=$1; S=$2
X=/data/q27/w392; P=/data/q27/w381/pack
CARD=${CARD:?the scheduler sets CARD}
export ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib; unset HIP_VISIBLE_DEVICES
cd $X; mkdir -p logs done runs
ev() {   # LABEL TAGS K [tool args]
  local LABEL=$1 TAGS=$2 K=$3; shift 3
  for T in ${TAGS//,/ }; do
    O=$X/runs/$LABEL/$T; mkdir -p $O
    [ -s $O/tool.k$K.jsonl ] && continue
    read KEY HN SIG CD < <(python3 - "$T" <<'PY'
import json,sys
for t in json.load(open('/data/q27/w392/bench-set.json'))['tensors']:
    if t['tag']==sys.argv[1]: print(t['key'],t['hname'],t['sigma_reg'],int(t['tile_cd']))
PY
)
    CDA=""; [ "$CD" = 1 ] && CDA="--tile-cd 3"
    $X/build-$B/exl3v3_tool tensor --key $KEY --hname $HN --K $K --ckpt $P/ckpt --hess $P/hess --hout $P/hout --scaled-hessian --sigma $SIG \
      --seed 0 --out $O/r $CDA "$@" > $O/tool.k$K.jsonl.part 2> $O/tool.k$K.err && mv $O/tool.k$K.jsonl.part $O/tool.k$K.jsonl
    echo "$(date +%T) card $CARD $LABEL $T K$K rc=$? $(grep -o '"quantize":[0-9.]*' $O/tool.k$K.jsonl | tr '\n' ' ')"
  done
}
cor() { LQ_PSP_STATS=1 ev c${1}r$2-$B $3 $4 --psp-mode 2 --psp-members $1 --psp-rounds $2 --warm; }
HT=L3k,L39o,L10gate; HK=5,5.5,6,6.5,7; LT=L3k,L39o,L20out; LK=1.25,1.5,1.75
case $S in
  st) L=logs/selftest-$B-box2.log; [ -s $L ] || { $X/build-$B/exl3v3_tool psp > $L.part 2>&1; echo "rc=$?" >> $L.part; mv $L.part $L; }
      grep -q '"psp_selftest":"pass"' $L || exit 1;;
  fin) # the final head: selftest + psp=off / psp=on / psp=fast(K >= 5) records vs build-base (97f4277), L3k K 1.5,2,2.5,5.5
      L=logs/selftest-$B-box2.log; [ -s $L ] || { $X/build-$B/exl3v3_tool psp > $L.part 2>&1; echo "rc=$?" >> $L.part; mv $L.part $L; }
      grep -q '"psp_selftest":"pass"' $L || exit 1
      KEY=model.language_model.layers.3.self_attn.k_proj; HN=model.language_model.layers.3.input; C=bc-$B; mkdir -p $C
      for v in "base build-base" "new build-$B"; do set -- $v
        for m in off psp; do A=""; [ $m = psp ] && A="--psp"
          $X/$2/exl3v3_tool tensor --key $KEY --hname $HN --K 1.5,2,2.5,5.5 --ckpt $P/ckpt --hess $P/hess --hout $P/hout \
            --scaled-hessian --sigma 0.005 --seed 0 --out $C/$1-$m $A > $C/$1-$m.jsonl 2> $C/$1-$m.err
        done
      done
      $X/build-$B/exl3v3_tool tensor --key $KEY --hname $HN --K 5.5 --ckpt $P/ckpt --hess $P/hess --hout $P/hout \
        --scaled-hessian --sigma 0.005 --seed 0 --out $C/new-fast --psp-mode 2 > $C/new-fast.jsonl 2> $C/new-fast.err
      { for m in off psp; do n=0; d=0; for f in $C/base-$m.k*; do g=${f/base-/new-}; if cmp -s $f $g; then n=$((n+1)); else d=$((d+1)); echo "differs: $f"; fi; done; echo "$m: identical $n different $d"; done
        n=0; d=0; for f in $C/new-psp.k5.5.*; do g=${f/new-psp/new-fast}; if cmp -s $f $g; then n=$((n+1)); else d=$((d+1)); fi; done; echo "fast == psp at K 5.5: identical $n different $d"; } > logs/bc-$B-box2.log
      cat logs/bc-$B-box2.log;;
  hiA) ev plain $HT $HK --warm; for m in 512 256 128; do cor $m 2 $HT $HK; done;;
  hiB) for m in 512 256 128; do cor $m 1 $HT $HK; done; ev psp $HT $HK --psp;;
  loA) ev plain $LT $LK --warm; cor 512 2 $LT $LK; cor 256 2 $LT $LK; cor 512 1 $LT $LK; ev psp L3k $LK --psp;;
  loB) ev psp L39o $LK --psp;;
  loC) ev psp L20out $LK --psp;;
esac
touch done/$S-$B
echo "$(date +%T) STAGE $S $B DONE (card $CARD)"
