#!/bin/bash
cd /data/work/w490/search; while ! grep -q BARDONE bar.log; do sleep 10; done; ./isearch_r ring K=1.5 L=20 np=14 seed=2490 nt=2048 fit=8 out=rg/bar_K1.5 < rg/barin_K1.5; echo BAR15DONE
