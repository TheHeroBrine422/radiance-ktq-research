#!/bin/bash
# smoke_w359.sh WORKDIR -- (restartable: finished arms are skipped) hand-made V = 2 / V = 4 / LUT programs vs mad and GF2 (colo; NOT a search result).
# Tiles: seed 555 from 3000 (outside B0 0..63, B1 1000..1511 and LF 200000..; never seed 777, the finals' set), 256 tiles,
# scale = parabola over 5 points around the rate's centre. LUT tables: lutfit on seed 555 tiles 200000.. (2048 tiles, 8 rounds).
set -e
W=${1:-/data/work/w359}; cd $W; mkdir -p smoke; export OMP_NUM_THREADS=1
MAD='v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f'
C=( "mad|$MAD"
    "gf2|ref=tab:/data/work/w277/cb/gf2_L16.i16"
    "v2run1|v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e"
    "v2w2madu|v=2;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=2:madu:0:9e3779/7f4a7c15;t=bs;M=3f3f3f3f.3f3f3f3f"
    "v2w2madt|v=2;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=2:madt:0:9e3779/7f4a7c15;t=bs;M=3f3f3f3f.3f3f3f3f"
    "v4w2madu|v=4;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=2:madu:0:9e3779/7f4a7c15;t=bs;M=7f7f7f7f.7f7f7f7f"
    "v4w3madu|v=4;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=3:madu:0:9e3779/7f4a7c15:85ebca/c2b2ae35;t=bs;M=3f3f3f3f.3f3f3f3f.3f3f3f3f"
    "v4w4madu|v=4;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=4:madu:0:9e3779/7f4a7c15:85ebca/c2b2ae35:27d4eb/165667b1;t=bs;M=3f3f3f3f.3f3f3f3f.3f3f3f3f.3f3f3f3f"
    "v4w4madt|v=4;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=4:madt:0:9e3779/7f4a7c15:85ebca/c2b2ae35:27d4eb/165667b1;t=bs;M=3f3f3f3f.3f3f3f3f.3f3f3f3f.3f3f3f3f" )
LUT2='v=2;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=lut;b=11;sh=21'
LUT4='v=4;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=lut;b=10;sh=22'
# 1. LUT fits (per rate)
for K in 2 3 4; do
  ./cs355 lutfit code="$LUT2" K=$K nt=2048 rounds=8 out=smoke/lut2_K$K.lut 2>/dev/null &
  ./cs355 lutfit code="$LUT4" K=$K nt=2048 rounds=8 out=smoke/lut4_K$K.lut 2>/dev/null &
done
# 2. programs: L16 all, L20 the V = 4 ones + mad
for K in 2 3 4; do for c in "${C[@]}"; do n=${c%%|*}; s=${c#*|}
  for L in 16 20; do
    [ $L = 20 ] && [[ $n != v4* && $n != mad ]] && continue
    [ -f smoke/${n}_K${K}_L$L.jsonl ] || ./cs355 keff code="$s" K=$K L=$L nt=256 first=3000 seed=555 rel=0.9,0.95,1,1.05,1.1 out=smoke/${n}_K${K}_L$L 2>/dev/null &
  done
done; done
wait
for K in 2 3 4; do
  for v in 2 4; do s=$LUT2; [ $v = 4 ] && s=$LUT4
    [ -f smoke/lut${v}_K${K}_L16.jsonl ] || ./cs355 keff code="$s;F=$W/smoke/lut${v}_K$K.lut" K=$K L=16 nt=256 first=3000 seed=555 rel=0.85,0.9,0.95,1,1.05 out=smoke/lut${v}_K${K}_L16 2>/dev/null &
  done
done; wait
# 3. wide scale grid (0.6..1.2) for every arm (multi-value codes at small memory want scales well below 1)
mkdir -p smoke_w
for f in smoke/*_K*_L*.jsonl; do b=$(basename $f .jsonl)
  code=$(python3 -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['code'])" $f); K=${b%_L*}; K=${K##*_K}; L=${b##*_L}
  [ -f smoke_w/$b.jsonl ] || ./cs355 keff code="$code" K=$K L=$L nt=256 first=3000 seed=555 rel=0.6,0.7,0.8,0.9,1,1.1,1.2 out=smoke_w/$b 2>/dev/null &
done; wait
echo smoke done
