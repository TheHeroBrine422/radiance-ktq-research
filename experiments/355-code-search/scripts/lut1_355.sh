#!/bin/bash
# lead 12-13 (#355): V = 1 LUT codes (hash -> 2^b int8 table, Lloyd-fitted per K, L) at L16 / L20, b 12 / 14, vs mad at the same L, paired seed-777 tiles.
cd /data/work/w359/lut1 || exit 1
one() { K=$1; L=$2; b=$3
  S="v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=lut;b=$b;sh=$((32-b))"; T=lut.b$b.K$K.L$L.lut
  [ -s $T ] || ../cs355 lutfit code="$S" K=$K L=$L nt=512 rounds=8 out=$T.part > /dev/null 2>&1 && mv $T.part $T 2>/dev/null
  echo "$S;F=/data/work/w359/lut1/$T" > list.b$b.K$K.L$L.txt
  [ -s keff.b$b.K$K.L$L.jsonl ] || ../cs355 keff codes=list.b$b.K$K.L$L.txt K=$K L=$L nt=512 first=0 seed=777 rel=0.9,0.95,1,1.05,1.1 dtile=1 out=keff.b$b.K$K.L$L.part > /dev/null 2>&1 && mv keff.b$b.K$K.L$L.part.jsonl keff.b$b.K$K.L$L.jsonl 2>/dev/null; mv keff.b$b.K$K.L$L.part.D.f64 keff.b$b.K$K.L$L.D.f64 2>/dev/null
}
mad() { K=$1; L=$2; echo "v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f" > list.mad.K$K.L$L.txt
  [ -s keff.mad.K$K.L$L.jsonl ] || ../cs355 keff codes=list.mad.K$K.L$L.txt K=$K L=$L nt=512 first=0 seed=777 rel=0.9,0.95,1,1.05,1.1 dtile=1 out=keff.mad.K$K.L$L.part > /dev/null 2>&1 && mv keff.mad.K$K.L$L.part.jsonl keff.mad.K$K.L$L.jsonl 2>/dev/null; mv keff.mad.K$K.L$L.part.D.f64 keff.mad.K$K.L$L.D.f64 2>/dev/null
}
export -f one mad
{ for K in 2 2.5 3 4; do for L in 16 20; do echo "mad $K $L"; for b in 12 14; do echo "one $K $L $b"; done; done; done; } | xargs -P 24 -I{} bash -c '{}'
echo "LUT1 DONE" 
