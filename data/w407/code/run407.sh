#!/bin/bash
# run407.sh STAGE... -- (dad1) w407 checks of ktquant PR #12 (psp), each restartable (outputs .part -> rename, finished skipped).
#   build     tool builds: src-new (HEAD) device + host (HIPCC=none), src-base (c3b8b97 = rebased PR before the review fixes) device;
#             libktquant.so from src-new against the 2.9.0 SDK
#   host      host selftest (build-host)
#   card      card checks on build-new: selftest, psp (default rates: corridor K 1..4 incl. fractional masks, psp=fast == psp at K >= 5),
#             tiles, blockorder (+ --hout 1), c9; card0.lock held per command only
#   bc        records of build-base vs build-new: L3k (two-sided) at K 1.5,2,2.5,5.5: psp off / psp / psp-mode 2 (byte compare)
#   smoke     rad-convert of Qwen3.5-0.8B (w382a's recipe, psp=fast, 126 trunk weights at K 2.5) with build-new's libktquant.so,
#             KTQUANT_REPORT lines, serve + one greedy chat; the .rad is deleted afterwards (disk)
set -u
W=/data/w407; cd $W; mkdir -p logs
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
P=/data/w381/pack
step() { local L=$1; shift; [ -s $L ] && { echo "skip $L"; return 0; }; "$@" > $L.part 2>&1; echo "rc=$?" >> $L.part; mv $L.part $L; tail -n 3 $L; }
lk() { flock /root/card0.lock "$@"; }
for S in "$@"; do case $S in
build)
  step logs/build-new.log env JOBS=6 HIPCC=hipcc bash src-new/native/tools/build.sh $W/build-new
  step logs/build-host.log env HIPCC=none bash src-new/native/tools/build.sh $W/build-host
  step logs/build-base.log env JOBS=6 HIPCC=hipcc bash src-base/native/tools/build.sh $W/build-base
  step logs/build-plugin.log env JOBS=6 RADIANCE_SDK=/data/w366/sdk290 bash src-new/native/build_ktquant_oot.sh $W/plugin;;
host)
  step logs/host-selftest.log build-host/exl3v3_tool selftest;;
card)
  step logs/card-selftest.log lk build-new/exl3v3_tool selftest
  step logs/card-psp.log lk build-new/exl3v3_tool psp
  step logs/card-tiles.log lk build-new/exl3v3_tool tiles
  step logs/card-blockorder.log lk build-new/exl3v3_tool blockorder
  step logs/card-blockorder-hout.log lk build-new/exl3v3_tool blockorder --K 2.5 --hout 1
  step logs/card-c9.log lk build-new/exl3v3_tool c9
  step logs/card-psp-badopts.log lk build-new/exl3v3_tool tensor --key model.language_model.layers.3.self_attn.k_proj --hname model.language_model.layers.3.input \
      --K 2 --ckpt $P/ckpt --hess $P/hess --psp-mode 2 --psp-members 1024;;
bc)
  L=logs/bc.log; mkdir -p bc
  if [ ! -s $L ]; then
    KEY=model.language_model.layers.3.self_attn.k_proj; HN=model.language_model.layers.3.input
    for v in "base build-base" "new build-new"; do set -- $v
      for m in off psp fast; do A=""; [ $m = psp ] && A="--psp"; [ $m = fast ] && A="--psp-mode 2"
        lk $2/exl3v3_tool tensor --key $KEY --hname $HN --K 1.5,2,2.5,5.5 --ckpt $P/ckpt --hess $P/hess --hout $P/hout \
          --scaled-hessian --sigma 0.005 --seed 0 --out bc/$1-$m $A > bc/$1-$m.jsonl 2> bc/$1-$m.err
      done
    done
    { for m in off psp fast; do n=0; d=0; for f in bc/base-$m.k*; do g=${f/base-/new-}; if cmp -s $f $g; then n=$((n+1)); else d=$((d+1)); echo "differs: $f"; fi; done; echo "$m: identical $n different $d"; done; } > $L.part
    mv $L.part $L
  fi
  cat $L;;
smoke)
  D=$W/conv08; mkdir -p $D home/quantizers
  [ -e home/architectures ] || ln -s /data/w382a/home-p97/architectures home/architectures
  [ -e home/kernels ] || ln -s /data/w382a/home-p97/kernels home/kernels
  cp -f plugin/libktquant.so home/quantizers/libktquant.so
  [ -e home/quantizers/libquant.so ] || ln -s /data/w366/sdk290/share/radiance/quantizers/libquant.so home/quantizers/libquant.so
  cp -n /data/w382a/conv08/recipe-fast.txt $D/recipe-fast.txt
  sed "s#/data/w382a/conv08/fast.rad#$D/fast.rad#; s#port: 8392#port: 8407#" /data/w382a/conv08/fast.yaml > $D/fast.yaml
  if [ ! -s logs/smoke.log ]; then
    {
      cd $D
      t0=$(date +%s)
      if [ ! -f fast.rad ]; then
        rm -f fast.report.jsonl
        lk env RADIANCE_HOME=$W/home KTQUANT_REPORT=$D/fast.report.jsonl /data/w366/sdk290/bin/rad-convert /data/w383/m08b --gpus 0 \
          --recipe recipe-fast.txt --set quantization_config.quant_method=ktq -o fast.rad.part > fast.conv.log 2>&1 && mv fast.rad.part fast.rad
      fi
      echo "convert rc=$? wall $(( $(date +%s) - t0 )) s"; tail -n 3 fast.conv.log
      if [ -f fast.rad ]; then
        flock /root/card0.lock bash -c "RADIANCE_HOME=$W/home /data/w366/sdk290/bin/radiance --config $D/fast.yaml > $D/fast.serve.log 2>&1 & sp=\$!; ok=0
          for i in \$(seq 1 120); do kill -0 \$sp 2>/dev/null || break; curl -sf http://127.0.0.1:8407/health > /dev/null 2>&1 && { ok=1; break; }; sleep 2; done
          if [ \$ok = 1 ]; then curl -s http://127.0.0.1:8407/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"q\",\"temperature\":0,\"max_tokens\":80,\"messages\":[{\"role\":\"user\",\"content\":\"Name the three largest planets of the solar system and one fact about each. Answer briefly, no thinking.\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}' > $D/fast.gen.json; fi
          kill \$sp 2>/dev/null; for i in \$(seq 1 30); do kill -0 \$sp 2>/dev/null || break; sleep 1; done; kill -9 \$sp 2>/dev/null; wait \$sp 2>/dev/null; echo serve ok=\$ok"
        echo "gen: $(head -c 600 fast.gen.json)"
        echo "report lines: $(wc -l < fast.report.jsonl); psp=fast lines: $(grep -c '"psp":"fast"' fast.report.jsonl); served: $(grep -c '"psp_served":1' fast.report.jsonl)"
        head -n 2 fast.report.jsonl
        rm -f fast.rad
      fi
    } > $W/logs/smoke.log.part 2>&1
    mv $W/logs/smoke.log.part $W/logs/smoke.log
  fi
  cat logs/smoke.log;;
esac; done
echo "RUN407 $* DONE"
