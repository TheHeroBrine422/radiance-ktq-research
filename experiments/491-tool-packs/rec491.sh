#!/bin/bash
# rec491.sh (box2, a two-card labq step: cards held): radiance --kld-record of off491/corpus.jsonl (TP2, bf16 KV, top-512; chain232.py's recorder and settings), then both gen masks.
set -e
T=/hero/q27/w506; Q=/data/q27; cd $T/off491; G=$T/off491/golden
[ -s $G/gen.u8.model ] && exit 0
if [ ! -s $G/kld.json ]; then
  rm -rf $G.part
  cat > rec.yaml <<Y
memory:
  host-headroom-mib: 8192
models:
  w506_off:
    model: $Q/models/qwen38-27b-bf16
    tp: 2
    kv-cache-dtype: bf16
    max-model-len: 8192
    max-num-seqs: 4
    kld-record: $G.part
    kld-corpus: $T/off491/corpus.jsonl
    kld-top: 512
Y
  LD_LIBRARY_PATH=/opt/rocm-10.1/lib:$Q/ffmpeg-libs RADIANCE_HOME=$Q/w206/install/share/radiance $Q/w206/install/bin/radiance --config rec.yaml > rec.log 2>&1
  test -s $G.part/kld.json; mv $G.part $G
fi
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES=
$Q/venv/bin/python $Q/w338/code/tools/qad/qad181/genmask181.py make $G $G/gen.u8 $Q/models/qwen38-27b-bf16
$Q/venv/bin/python $T/mask491.py $G --write
