#!/bin/bash
# smokebase407.sh: the same 0.8B psp=fast conversion with c3b8b97's libktquant.so (base) and a second run with HEAD's (new2),
# per-weight proxy_err compared with the first HEAD run (conv08/fast.report.jsonl); .rad files deleted
cd /data/w407; export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
[ -f plugin-base/libktquant.so ] || JOBS=6 RADIANCE_SDK=/data/w366/sdk290 bash src-base/native/build_ktquant_oot.sh /data/w407/plugin-base > logs/build-plugin-base.log 2>&1
for v in base new2; do
  H=/data/w407/home-$v; mkdir -p $H/quantizers
  [ -e $H/architectures ] || ln -s /data/w382a/home-p97/architectures $H/architectures
  [ -e $H/kernels ] || ln -s /data/w382a/home-p97/kernels $H/kernels
  [ $v = base ] && cp -f plugin-base/libktquant.so $H/quantizers/ || cp -f plugin/libktquant.so $H/quantizers/
  [ -e $H/quantizers/libquant.so ] || ln -s /data/w366/sdk290/share/radiance/quantizers/libquant.so $H/quantizers/libquant.so
  [ -s conv08/$v.report.jsonl ] && continue
  ( cd conv08 && flock /root/card0.lock env RADIANCE_HOME=$H KTQUANT_REPORT=/data/w407/conv08/$v.report.part /data/w366/sdk290/bin/rad-convert /data/w383/m08b --gpus 0 \
      --recipe recipe-fast.txt --set quantization_config.quant_method=ktq -o $v.rad.part > $v.conv.log 2>&1; echo "$v rc=$?"; rm -f $v.rad.part $v.rad.part.journal; mv $v.report.part $v.report.jsonl )
done
python3 - > logs/smokebase.log <<P
import json, math
def load(p):
    return {j["weight"]: j for j in map(json.loads, open(p))}
a = load("conv08/fast.report.jsonl")
for v in ("base", "new2"):
    b = load(f"conv08/{v}.report.jsonl"); ks = sorted(set(a) & set(b))
    same = sum(a[k]["proxy_err"] == b[k]["proxy_err"] for k in ks)
    r = [b[k]["proxy_err"] / a[k]["proxy_err"] for k in ks]
    print(f"new(run1) vs {v}: {len(ks)} weights, identical proxy_err {same}, geo {math.exp(sum(map(math.log, r)) / len(r)):.6f}, min {min(r):.6f}, max {max(r):.6f}")
P
cat logs/smokebase.log
