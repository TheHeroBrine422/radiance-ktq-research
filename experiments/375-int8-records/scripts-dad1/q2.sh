#!/bin/bash
# w375 q2: the t25 int8 container vs its dequantised-bf16 splice (2.50 base), then the all-mad and int8 analyses
cd /data/w375
while pgrep -x q1.sh > /dev/null; do sleep 20; done
./read.sh i8-t25 /data/w375/rel/i8-t25.rad
./read.sh sp-t25 /data/w375/rel/sp-t25.rad
G=/data/w299/golden-jc228
python3 -I code/ana375.py $G res/base-stock.json.rows res/base-new.json.rows res/ana-base.json > res/ana-base.txt 2>&1
python3 -I code/ana375.py $G res/sp-t25.json.rows res/i8-t25.json.rows res/ana-t25.json > res/ana-t25.txt 2>&1
python3 -I code/ana375.py $G res/base-new.json.rows res/i8-t25.json.rows res/ana-base-i8.json > res/ana-base-i8.txt 2>&1
echo Q2DONE
