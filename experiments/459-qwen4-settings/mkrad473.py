#!/usr/bin/env python3
"""mkrad473.py K -- (box2, CPU) the level's container: 40 trunk layers from level-K<k>, the head at K 4 in both levels, everything else (hyper-connections, router, indexer, PLE table, GDN a / b, embedding, vision) bf16 as in the reference; no MTP."""
import json, os, subprocess, sys
from safetensors import safe_open
W = os.environ.get("W473", "/hero/q27/w473"); K = sys.argv[1]; D = f"{W}/enc/level-K{K}"; out = f"{W}/rad/K{K}.rad"; CK = "/hero/q27/w387/ckpt-q4"; SDK = "/hero/q27/w463/sdk2120"; HOME = "/hero/q27/w463/home-main"
if os.path.exists(out + ".done"): sys.exit("have " + out)
if not os.path.lexists(D + "/head.safetensors"): os.symlink(f"{W}/enc/level-K4/head.safetensors", D + "/head.safetensors")
wm = {}
for f in [f"layer-{L:02d}.safetensors" for L in range(40)] + ["head.safetensors"]:
    with safe_open(f"{D}/{f}", "pt") as h: wm.update({k: f for k in h.keys()})
n = 30 * 3 + 10 * 4 + 40 * 3 * 257 + 1; assert len(wm) == 3 * n, (len(wm), 3 * n)
json.dump({"weight_map": wm}, open(D + "/model.safetensors.index.json", "w")); json.dump({"quantization_config": {"quant_method": "ktq"}, "num_hidden_layers": 40}, open(D + "/config.json", "w"))
json.dump([{"args": {"codebook": "mad", "mad_a": 0xD0474B, "mad_b": 0x2545F491}}], open(D + "/stamp.json", "w"))
R = ["attn_qg", "attn_k", "attn_v", "attn_output", "ssm_qkv", "ssm_z", "ssm_out", "ffn_gate_up_exps.*", "ffn_down_exps.*", "ffn_gate_up_shexp", "ffn_down_shexp"]
open(D + "/recipe", "w").write("".join(f"blk.*.{r}.weight ktqi src={D} codebook=mad\n" for r in R) + f"output.weight ktqi src={D} codebook=mad\nblk.*.ple_ngram.weight cast dtype=bf16\n")
cmd = ["nice", "-n", "10", SDK + "/bin/rad-convert", CK, "-o", out, "--recipe", D + "/recipe", "--set", "quantization_config.quant_method=ktq", "--tokenizer", CK + "/tokenizer-compat/tokenizer.json", "--chat-template", CK + "/tokenizer-compat/chat_template.jinja",
       "--max-spec", "0", "--max-ctx", "65536"]
r = subprocess.run(cmd, env=dict(os.environ, ROCR_VISIBLE_DEVICES="", RADIANCE_HOME=HOME, LD_LIBRARY_PATH="/opt/rocm/lib:/data/q27/ffmpeg-libs")).returncode
if r == 0: open(out + ".done", "w").write("ok\n")
print("RC", r); sys.exit(r)
