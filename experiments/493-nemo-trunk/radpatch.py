"""radpatch.py -- switch dense weights of a copy of keptn's nemochonk .rad between its int8 planes and the release's bf16 values, in place (INDEX #493).
  build BASE REF OUT   copy BASE to OUT, append REF's bf16 planes of every managed weight, write OUT.map.json
  arm OUT ROLE,..|base|all   rewrite the directory so exactly these roles are bf16
  show OUT             which roles are bf16 now
RAD2 layout from radiance abi/rad_format.h. Only directory entries, plane-table entries and two header fields change; appended data lies past the old end."""
import json, mmap, os, re, shutil, struct, sys

HDR = struct.Struct("<IIQ" + "Q" * 5 + "Q" * 16 + "Q" * 2 + "Q" * 6)
ENT = struct.Struct("<QQQII6qiiiIQQQ2Q")
PLANE = struct.Struct("<QQ")
ROLES = {  # role: (name regex below blk.N., expected count)
    "gdp_in": (r"gdp_in\.weight", 32), "gdp_out": (r"gdp_out\.weight", 32),
    "attn_qkv": (r"(attn_qkv|attn_idx_wq_b)\.weight", 16), "attn_out": (r"attn_output\.weight", 8),
    "dffn": (r"ffn_(up|down)\.weight", 8), "shexp": (r"ffn_(up|down)_shexp\.weight", 56),
    "latent": (r"ffn_latent_(in|out)\.weight", 56), "head": (None, 1),
}


def role_of(name):
    if name == "output.weight": return "head"
    m = re.fullmatch(r"blk\.\d+\.(.+)", name)
    if not m: return None
    for r, (rx, _) in ROLES.items():
        if rx and re.fullmatch(rx, m[1]): return r
    return None


class Rad:
    def __init__(self, path, write=False):
        self.f = open(path, "r+b" if write else "rb")
        self.h = list(HDR.unpack(self.f.read(HDR.size)))
        assert self.h[0] == 0x31444152 and self.h[1] == 2, "not RAD2"
        self.str_off, self.str_bytes = self.h[8], self.h[9]
        self.dir_off, self.n = self.h[12], self.h[13]
        self.plane_off = self.h[14]
        self.f.seek(self.str_off); strs = self.f.read(self.str_bytes)
        s = lambda o: strs[o:strs.index(b"\0", o)].decode()
        self.f.seek(self.dir_off); d = self.f.read(self.n * ENT.size)
        self.ent = {}
        for i in range(self.n):
            e = list(ENT.unpack_from(d, i * ENT.size)); self.ent[s(e[0])] = (i, e)

    def plane(self, k):
        self.f.seek(self.plane_off + k * PLANE.size); return PLANE.unpack(self.f.read(PLANE.size))

    def state(self, name):
        i, e = self.ent[name]
        return {"ent": e, "planes": [self.plane(e[15] + k) for k in range(e[14])]}

    def put(self, name, st):
        i, _ = self.ent[name]
        self.f.seek(self.dir_off + i * ENT.size); self.f.write(ENT.pack(*st["ent"]))
        for k, p in enumerate(st["planes"]):
            self.f.seek(self.plane_off + (st["ent"][15] + k) * PLANE.size); self.f.write(PLANE.pack(*p))


def build(base, ref, out):
    if os.path.exists(out + ".map.json"): print("have", out); return
    shutil.copyfile(base, out + ".part")
    b, r = Rad(out + ".part", write=True), Rad(ref)
    names = sorted(n for n in b.ent if role_of(n))
    count = {role: sum(role_of(n) == role for n in names) for role in ROLES}
    assert count == {role: v[1] for role, v in ROLES.items()}, count
    _, te = b.ent["token_embd.weight"]          # the checkpoint's own 2-D bf16: its encoding, quantizer and options
    _, rte = r.ent["token_embd.weight"]
    assert te[14] == 1 and rte[14] == 1
    end = os.path.getsize(out + ".part"); arms = {}
    for n in names:
        orig = b.state(n); src = r.state(n)
        rows_cols = src["ent"][5:5 + src["ent"][4]]
        assert orig["ent"][4:11] == src["ent"][4:11], (n, "shape")
        assert src["ent"][3] == rte[3] and len(src["planes"]) == 1, (n, "not bf16 in the reference")
        off, nb = src["planes"][0]
        assert nb == 2 * rows_cols[0] * rows_cols[1], n
        at = (end + 4095) // 4096 * 4096
        r.f.seek(off); b.f.seek(at); left = nb
        while left:
            c = r.f.read(min(left, 1 << 24)); assert c; b.f.write(c); left -= len(c)
        end = at + nb
        e = list(orig["ent"])
        e[1], e[2], e[3], e[14], e[16], e[17] = te[1], te[2], te[3], 1, at, nb
        arms[n] = {"role": role_of(n), "int8": orig, "bf16": {"ent": e, "planes": [(at, nb)]}}
    b.h[2] = end; b.h[23] = end - b.h[22]        # file_bytes, data_bytes
    b.f.seek(0); b.f.write(HDR.pack(*b.h)); b.f.flush(); os.fsync(b.f.fileno()); b.f.close()
    os.rename(out + ".part", out)
    with open(out + ".map.json.part", "w") as f: json.dump(arms, f)
    os.rename(out + ".map.json.part", out + ".map.json")
    for role in ROLES:
        v = [a for a in arms.values() if a["role"] == role]
        print(f"{role:9s} {len(v):3d} tensors  int8 {sum(x['int8']['ent'][17] for x in v) / 1e9:.3f} GB  bf16 {sum(x['bf16']['ent'][17] for x in v) / 1e9:.3f} GB")
    print("file", end, "bytes")


def arm(out, spec):
    want = set() if spec == "base" else set(ROLES) if spec == "all" else set(spec.split(","))
    assert want <= set(ROLES), want
    m = json.load(open(out + ".map.json")); r = Rad(out, write=True)
    for n, a in m.items(): r.put(n, a["bf16" if a["role"] in want else "int8"])
    r.f.flush(); os.fsync(r.f.fileno()); r.f.close()
    show(out, want)


def show(out, want=None):
    m = json.load(open(out + ".map.json")); r = Rad(out); got = {}
    for n, a in m.items():
        e = r.state(n)["ent"]; got.setdefault(a["role"], set()).add("bf16" if e[16] == a["bf16"]["ent"][16] else "int8")
    assert all(len(v) == 1 for v in got.values()), got
    bf = {k for k, v in got.items() if v == {"bf16"}}
    if want is not None: assert bf == want, (bf, want)
    print("bf16 roles:", ",".join(sorted(bf)) or "none")


if __name__ == "__main__":
    {"build": build, "arm": arm, "show": show}[sys.argv[1]](*sys.argv[2:])
