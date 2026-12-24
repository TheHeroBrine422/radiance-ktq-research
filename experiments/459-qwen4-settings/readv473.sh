#!/bin/bash
# readv473.sh K VAR NAME -- labq step (one card): the scales of arm $ARM (default: standard) into rad/K<k>[-VAR].rad (VAR "" = the baseline container), then the KL read as read473.sh does it -> reads/K<k>-NAME.json.
set -e
W=/hero/q27/w473; K=$1 V=$2 n=K$1-$3; o=$W/reads/$n; S=/hero/q27/w463/sdk2120
A=${ARM:-on-0-0_0_0}; echo writing > $W/rad/K$K${V:+-$V}.arm; VAR=$V /data/q27/venv/bin/python $W/code/arm473.py $K $A > $o.patch.log 2>&1 || { tail -n 20 $o.patch.log; exit 1; }
echo $A > $W/rad/K$K${V:+-$V}.arm
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=/hero/q27/w463/home-main
printf 'memory:\n  host-headroom-mib: 4096\nserver:\n  host: 127.0.0.1\n  port: 84%s3\n  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"\nmodels:\n  q:\n    model: %s\n    tp: 1\n    kv-cache-dtype: bf16\n    max-model-len: 17408\n    max-num-seqs: 1\n    max-num-batched-tokens: 2048\n    ngram-placement: disk\n    embedding-placement: ram\n    num-speculative-tokens: 0\n    kld-ref: %s\n    kld-out: %s.json\n' $CARD $W/rad/K$K${V:+-$V}.rad $W/kl/ref $o > $o.yaml
timeout 1800 $S/bin/radiance --config $o.yaml > $o.log 2>&1
grep 'kld:' $o.log | tail -n 3 | cut -c1-200; touch $o.ok
