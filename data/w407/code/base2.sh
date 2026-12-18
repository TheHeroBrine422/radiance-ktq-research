#!/bin/bash
# base2.sh: a second conversion with c3b8b97's plugin (determinism of the base build in the plugin path)
cd /data/w407/conv08; export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
while pgrep -f '[o]s407.sh' > /dev/null; do sleep 20; done
[ -s base2.report.jsonl ] || { flock /root/card0.lock env RADIANCE_HOME=/data/w407/home-base KTQUANT_REPORT=/data/w407/conv08/base2.report.part /data/w366/sdk290/bin/rad-convert /data/w383/m08b --gpus 0 \
    --recipe recipe-fast.txt --set quantization_config.quant_method=ktq -o base2.rad.part > base2.conv.log 2>&1; echo "rc=$?"; rm -f base2.rad.part base2.rad.part.journal; mv base2.report.part base2.report.jsonl; }
python3 -c "
import json
def load(p): return {j['weight']: j['proxy_err'] for j in map(json.loads, open(p))}
a=load('base.report.jsonl'); b=load('base2.report.jsonl'); n=load('fast.report.jsonl')
print('base vs base2 identical', sum(a[k]==b[k] for k in a), '/', len(a), '; base2 vs new', sum(n[k]==b[k] for k in a))
" > /data/w407/logs/base2.log
cat /data/w407/logs/base2.log
