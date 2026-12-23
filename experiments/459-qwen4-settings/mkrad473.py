#!/usr/bin/env python3
"""mkrad473.py K [VAR] -- VAR: the experts' gate_up from enc/var-VAR (gu473.py), every other tensor from the baseline level; (box2, CPU) the level's container: 40 trunk layers from level-K<k>, the head at K 4 in both levels, everything else (hyper-connections, router, indexer, PLE table, GDN a / b, embedding, vision) bf16 as in the reference; no MTP."""
import json, os, subprocess, sys
from safetensors import safe_open
W = os.environ.get("W473", "/hero/q27/w473"); K = sys.argv[1]; VAR = sys.argv[2] if len(sys.argv) > 2 else ""; D0 = f"{W}/enc/level-K{K}"; D = f"{W}/enc/src-K{K}-{VAR}" if VAR else D0; out = f"{W}/rad/K{K}{'-' + VAR if VAR else ''}.rad"; CK = "/hero/q27/w387/ckpt-q4"; SDK = "/hero/q27/w463/sdk2120"; HOME = "/hero/q27/w463/home-main"
if os.path.exists(out + ".done"): (print("have " + out), sys.exit(0))
if not os.path.lexists(D0 + "/head.safetensors"): os.symlink(f"{W}/enc/level-K4/head.safetensors", D0 + "/head.safetensors")
if VAR:
    os.makedirs(D, exist_ok=True)
    for f in [f"layer-{L:02d}.safetensors" for L in range(40)] + ["head.safetensors"]:
        if not os.path.lexists(f"{D}/{f}"): os.symlink(f"{D0}/{f}", f"{D}/{f}")
        if f != "head.safetensors" and not os.path.lexists(f"{D}/var-{f}"): os.symlink(f"{W}/enc/var-{VAR}/level-K{K}/{f}", f"{D}/var-{f}")
wm = {}
for f in [f"layer-{L:02d}.safetensors" for L in range(40)] + ["head.safetensors"]:
    with safe_open(f"{D}/{f}", "pt") as h: wm.update({k: f for k in h.keys()})
if VAR:
    for L in range(40):
        with safe_open(f"{D}/var-layer-{L:02d}.safetensors", "pt") as h:
            ks = list(h.keys()); assert len(ks) == 3 * 2 * 256 and all(k in wm and ".mlp.experts." in k and ("gate_proj" in k or "up_proj" in k) for k in ks), (L, len(ks))
            wm.update({k: f"var-layer-{L:02d}.safetensors" for k in ks})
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
