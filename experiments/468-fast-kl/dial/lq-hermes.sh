#!/bin/bash
# lq-hermes.sh base|swap (labq step, resumable): part A of PREREG-LOOP.md.  exit 75 = time is up, again
. /hero/q27/w481/code/env481.sh; export BUDGET=1380; H=ts/hermes.jsonl,ts/glaive.jsonl
case $1 in base) D=ts/J.jsonl,$H,ts/own.jsonl;; swap) D=$H;; *) exit 2;; esac
python3 -W ignore code/pos481.py ts/arms-$1.json $D ts/pos/$1 || exit $?
touch ts/pos/$1/DONE
