#!/bin/bash
# plugin tests (keptn's own, oracle at the same window / ring): $1 = builds
cd /data/w487; export LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0
for L in $1; do cd /data/w487/pt/t$L; r() { n=$1; shift; [ -s $n.rc ] || { flock /root/card0.lock timeout -k 10 580 "$@" > $n.log 2>&1; echo $? > $n.rc; }; echo "$L $n rc=$(cat $n.rc) fails=$(grep -c -i fail $n.log) $(tail -n 1 $n.log | cut -c1-150)"; }
r gpu ./ktqi_gpu_test $PWD/ktqi.so; r twopass ./test_twopass $PWD/ktqi.so; r moe_auto ./test_moe $PWD/ktqi.so --mode auto; r moe_dot ./test_moe $PWD/ktqi.so --mode dot; r moe_i8 ./test_moe $PWD/ktqi.so --mode i8; r ks ./test_ks $PWD/ktqi.so; done; echo PT_DONE
