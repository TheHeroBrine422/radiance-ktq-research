#!/usr/bin/env python3
"""arm473.py K ARM -- writes one arm's scales into rad/K<k>.rad in place (only suh / svh planes are ever written; every KTQ weight's scales are written for every arm, so no state is left from the arm before).
ARM = refit-swj-o_g_d[-jSEED]: refit on|off; swj none|<gate beta>; C9 alphas of attn_o, gdn_out (ssm_out), ffn_down (experts and shared; exps only: suffix e, shared only: s). jSEED: every svh entry moved by -1, 0 or +1 f16 step at random
(numerical floor).  First call on a container checks every record plane against the level.  Logs which tensors differ from the reference arm on-0-0_0_0 to logs/arms.jsonl."""
import collections, json, os, sys
import numpy as np
from safetensors import safe_open
sys.path.insert(0, "/hero/q27/w473/code/ktqkl")
from rad import Rad
W = os.environ.get("W473", "/hero/q27/w473"); K, ARM = sys.argv[1:3]; VAR = os.environ.get("VAR", ""); path = f"{W}/rad/K{K}{'-' + VAR if VAR else ''}.rad"; p = ARM.split("-j"); seed = int(p[1]) if len(p) > 1 else None
i = p[0].index("-"); refit = p[0][:i]; rest = p[0][i + 1:]; j = rest.index("-"); sw = rest[:j]; al = rest[j + 1:].split("_"); assert refit in ("on", "off", "offx", "offr", "offg") and len(al) == 3
beta = None if sw == "none" else float(sw); R = Rad(path); fd = os.open(path, os.O_RDWR); rng = np.random.default_rng(seed); chk = path + ".codes-ok"; changed = collections.Counter(); total = collections.Counter(); H = {}
FAM = {"attn_qg": ["self_attn.q_proj"], "attn_k": ["self_attn.k_proj"], "attn_v": ["self_attn.v_proj"], "attn_output": ["self_attn.o_proj"], "ssm_qkv": ["linear_attn.in_proj_qkv"], "ssm_z": ["linear_attn.in_proj_z"], "ssm_out": ["linear_attn.out_proj"]}
FAM.update({"ffn_gate_up_shexp": ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"], "ffn_down_shexp": ["mlp.shared_expert.down_proj"]})


def f(kind, tag, var=""):   # var: the experts' gate_up of a variant encode (gu473.py)
    if (kind, tag, var) not in H: H.clear() if len(H) > 12 else None; H[kind, tag, var] = safe_open(f"{W}/enc/{'var-' + var + '/' if var else ''}{kind}-K{'4' if tag == 'head' else K}/{tag}.safetensors", "np").__enter__()
    return H[kind, tag, var]


def var_of(fam): return VAR if fam == "ffn_gate_up_exps" else ""


def keys(n):
    if n == "output.weight": return "head", ["lm_head"], "head"
    s = n.split("."); L = int(s[1]); pre = f"model.language_model.layers.{L}."
    if s[2].endswith("_exps"): return f"layer-{L:02d}", [f"{pre}mlp.experts.{s[3]}.{x}" for x in (("gate_proj", "up_proj") if "gate_up" in s[2] else ("down_proj",))], s[2]
    return f"layer-{L:02d}", [pre + x for x in FAM[s[2]]], s[2]


def alpha(fam):
    if fam in ("attn_output", "ssm_out"): return float(al[0 if fam == "attn_output" else 1])
    if fam in ("ffn_down_exps", "ffn_down_shexp"):
        a = al[2]; return float(a.rstrip("es")) if not a.endswith("e" if fam == "ffn_down_shexp" else "s") else 0.
    return 0.


def scales(n, refit, beta, C9, jit):
    tag, ks, fam = keys(n); S = f("scales", tag, var_of(fam)); v = []
    if refit in ("offx", "offr", "offg"):   # refit off on part of the tensors: the routed experts / everything else / the routed gate_up
        refit = "off" if {"offx": fam.endswith("_exps"), "offr": not fam.endswith("_exps"), "offg": fam == "ffn_gate_up_exps"}[refit] else "on"; u = [S.get_tensor(f"{k}|suh_{refit}") for k in ks]
    for k in ks:
        x = S.get_tensor(f"{k}|svh_{refit}").astype(np.float32); c = None
        if beta is not None and fam.startswith("ffn_gate_up"):
            c = S.get_tensor(f"{k}|cu_{refit}") if k.endswith("up_proj") else np.clip(S.get_tensor(f"{k}|cg_{refit}").astype(np.float64) * S.get_tensor(f"{k}|r_{refit}").astype(np.float64) ** beta, .5, 2)
        a = alpha(fam) if C9 else 0.
        if a: c = (1 - np.clip(S.get_tensor(f"{k}|e_{refit}").astype(np.float64), 0, .5)) ** (-a / 2)
        y = (x * c.astype(np.float32) if c is not None else x).astype(np.float16)
        if jit: b = y.view(np.uint16).astype(np.int32); y = np.where((b & 0x7FFF) > 0x400, b + rng.integers(-1, 2, b.shape), b).astype(np.uint16).view(np.float16)
        assert np.isfinite(y).all(), n; v.append(y)
    return u, np.concatenate(v), fam


ks = R.ktq(); assert len(ks) == 30 * 3 + 10 * 4 + 40 * 2 * 257 + 1, len(ks)
for n in ks:
    e = R.entries[n]; u, v, fam = scales(n, refit, beta, True, seed is not None); ru, rv, _ = scales(n, "on", 0., False, False); total[fam] += 1; changed[fam] += any((a != b).any() for a, b in zip(u, ru)) or bool((v != rv).any())
    pl = {"suh": u[0].tobytes(), "svh": v.tobytes()}
    if len(u) == 2: pl["suh.1"] = u[1].tobytes()
    assert set(e.planes) == {"record", "codes"} | set(pl), (n, e.planes)
    if not os.path.exists(chk):
        tag, kk, fm = keys(n); rec = b"".join(np.ascontiguousarray(f("level", tag, var_of(fm)).get_tensor(k + ".trellis").transpose(1, 0, 2)).tobytes() for k in kk); assert rec == R.read(n, "record"), n
    for r, b in pl.items(): off, m = e.planes[r]; assert m == len(b), (n, r, m, len(b)); assert os.pwrite(fd, b, off) == m
os.fsync(fd); open(chk, "w").write("every record plane equals the level's\n")
open(f"{W}/logs/arms.jsonl", "a").write(json.dumps({"K": K, "var": VAR, "arm": ARM, "tensors_that_differ_from_on-0-0_0_0": {k: f"{changed[k]} of {total[k]}" for k in sorted(total)}}) + "\n")
