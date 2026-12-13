#!/bin/bash
# lane365.sh JOBS.txt OUTROOT THREADS -- lines "set key K seed passes band". The first lane to mkdir a job's lock runs its passes in order.
# Arms (f1 / f2: float-table bound, no int8: t1's valf -> f2 -> f3): a = mad; b = global Lloyd table of the K band, writes refit t1; c1 = t1 -> t2; c2 = t2 -> t3; c3 = t3. Outputs OUTROOT/<set>/<arm>/, tables OUTROOT/<set>/tabs/<tag>.t<r>.npz.
J=$1; O=$2; T=$3; S=/data/work/w365/src/365-per-tensor-tables; G=/data/work/w365/tabs
mkdir -p $O/locks
while read set key K so passes band; do
  mkdir $O/locks/$set-$key-$passes 2>/dev/null || continue
  tag=$(echo $key | sed 's/.*layers.//'); mkdir -p $O/$set/tabs; TB=$O/$set/tabs/$tag
  for arm in ${passes//,/ }; do
    case $arm in
      a)  bash $S/pass365.sh $O/$set/a $key $K $so $T ;;
      b)  bash $S/pass365.sh $O/$set/b $key $K $so $T $G/global.K$band.npz $TB.t1.npz ;;
      c1) bash $S/pass365.sh $O/$set/c1 $key $K $so $T $TB.t1.npz $TB.t2.npz ;;
      c2) bash $S/pass365.sh $O/$set/c2 $key $K $so $T $TB.t2.npz $TB.t3.npz ;;
      c3) bash $S/pass365.sh $O/$set/c3 $key $K $so $T $TB.t3.npz ;;
      f1) TAB_FLOAT=1 bash $S/pass365.sh $O/$set/f1 $key $K $so $T $TB.t1.npz $TB.f2.npz ;;
      f2) TAB_FLOAT=1 bash $S/pass365.sh $O/$set/f2 $key $K $so $T $TB.f2.npz $TB.f3.npz ;;
    esac || { echo "$(date +%T) chain stopped $set $key at $arm" >> $O/lane.log; break; }
  done
done < $J
