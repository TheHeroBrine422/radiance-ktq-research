#!/bin/bash
# ab16463.sh -- direct build-vs-build KL at 16-token chunks (record main, score merged), then delete both references; then one PMC trace trial.
set -u
W=/hero/q27/w463; T=$W/tools; R=$W/res
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs ROCR_VISIBLE_DEVICES=2,3 KTQI_MOE_H_A8=1
sed -e "s|kld-ref: .*|kld-record: $R/kld-ref16|" -e "/kld-out:/d" -e "s|max-num-batched-tokens: .*|max-num-batched-tokens: 16|" $R/kl-aa.yaml > $R/ab16-rec.yaml
echo "    kld-corpus: $R/kl.jsonl" >> $R/ab16-rec.yaml
RADIANCE_HOME=$W/home-main timeout 1800 $W/sdk2120/bin/radiance --config $R/ab16-rec.yaml > $R/ab16-rec.log 2>&1 || echo FAILED rec
sed -e "s|kld-ref: .*|kld-ref: $R/kld-ref16|" -e "s|kld-out: .*|kld-out: $R/ab16.json|" -e "s|max-num-batched-tokens: .*|max-num-batched-tokens: 16|" $R/kl-aa.yaml > $R/ab16.yaml
RADIANCE_HOME=$W/home-merged timeout 1800 $W/sdk2120/bin/radiance --config $R/ab16.yaml > $R/ab16.log 2>&1 || echo FAILED ab16
rm -rf $R/kld-ref16 $R/kld-ref
echo AB16_DONE
timeout 900 $T/trace463.sh pmc-dec1-off merged off dec:1 GL2C_EA_RDREQ_32B_sum GL2C_EA_RDREQ_64B_sum GL2C_EA_RDREQ_128B_sum GL2C_EA_RDREQ_256B_sum GL2C_EA_WRREQ_sum GL2C_EA_WRREQ_64B_sum
echo PMC_DONE
