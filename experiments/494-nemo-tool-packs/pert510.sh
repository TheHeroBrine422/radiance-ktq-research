#!/bin/bash
# pert510.sh build|read A|B -- (box2, labq) the noise floor as w465 / w492 took it: the release weights with 0.1 % of the 7 test layers' expert weights moved one
# step (w465 floor465.py), which re-rolls the MoE routing.  A = w465's own perturbation (seed 465, its enc/floor), B = seed 466.  A container (61 GB) is built on
# the CPU, read on the golden by read510.sh and deleted.
. /hero/q27/w465/tools/env.sh; W=/hero/q27/w510; C=/hero/q27/w465/code; a=$2; R=$W/rad/pert$a.rad; mkdir -p $W/rad $W/enc $W/logs
case $1 in
build)
  [ -e $R.done ] || [ -e $W/reads/pert$a.json.rows ] && exit 0
  export ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=$C
  if [ $a = A ]; then D=/hero/q27/w465/enc/floor; else
    D=$W/enc/pertB; nice python3 $C/floor465.py $D 1e-3 9,18,27,36,45,54,64 466 || exit 3
    nice python3 -I - <<'P' || exit 4
import json, os
D, CK = "/hero/q27/w510/enc/pertB", os.environ["CK"]; ck = D + "/ck"; os.makedirs(ck, exist_ok=True)
ix = json.load(open(CK + "/consolidated.safetensors.index.json")); ch = []
for f in os.listdir(CK):
    if f != "consolidated.safetensors.index.json" and not os.path.lexists(f"{ck}/{f}"): os.symlink(f"{CK}/{f}", f"{ck}/{f}")
old = json.load(open("/hero/q27/w465/enc/floor/ck/consolidated.safetensors.index.json"))["weight_map"]
for k, f in old.items():                      # the same tensors as w465's view, from this seed's files
    if f.startswith("consolidated-L"):
        if not os.path.lexists(f"{ck}/{f}"): os.symlink(f"{D}/{f[len('consolidated-'):]}", f"{ck}/{f}")
        ix["weight_map"][k] = f; ch.append(k)
assert len(ch) == 7 * 1024, len(ch)
json.dump(ix, open(ck + "/consolidated.safetensors.index.json", "w")); open(D + "/changed.txt", "w").write("\n".join(sorted(ch)) + "\n")
P
  fi
  cd /hero/q27/w463/src-rad && nice -n 10 $SDK/bin/rad-convert $D/ck -o $R --set quantization_config.quant_method=ktq --tokenizer /hero/q27/w465/tok/tokenizer.json \
    --chat-template deploy/chat-templates/mistrallarge5.jinja --max-spec 0 --reuse /hero/q27/w465/rad/ref.rad --changed $D/changed.txt --recipe data/recipes/nemochonk-nano-native.recipe || exit 5
  touch $R.done ;;
read)
  mkdir -p $W/reads; [ -e $W/reads/pert$a.json.rows ] || bash $W/code/read510.sh $R $W/reads/pert$a.json || exit 4
  rm -f $R $R.done; grep -E " kld: " $W/reads/pert$a.json.log | tail -n 5 ;;
*) exit 2 ;;
esac
