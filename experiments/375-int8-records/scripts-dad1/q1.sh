#!/bin/bash
# w375 q1: the all-mad check (2.50 V1 base through this branch's plugins vs keptn main's)
cd /data/w375
B=/data/w299/rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad
./read.sh base-new $B
HOME_DIR=home-base ./read.sh base-stock $B
echo Q1DONE
