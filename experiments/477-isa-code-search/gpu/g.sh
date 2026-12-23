#!/bin/bash
# g.sh L K SEED FIRST NT RING LIST OUT [opts]: gx on the codes of LIST that OUT does not hold yet
cd /data/w490/gx; touch $8; awk -F'\t' -v k="$2|$1|$6|$3" 'FILENAME==ARGV[1]{if($4"|"$3"|"$5"|"$6==k)d[$2]=1;next} !/^#/&&!($2 in d)&&!s[$2]++' $8 $7 > $8.todo.$2.$1; ./gx $1 $2 $3 $4 $5 $6 $8 ${@:9} < $8.todo.$2.$1
