#!/usr/bin/env python3
"""w301 radisa-cmp.py BASE.json HEAD.json [--spills] -- two `radisa check-all --format json` reports, compared per file and per kernel:
file status, errors (rule, kernel, message head), warning (severity review) counts by rule with the kernels that gained / lost one,
and with --spills the per-kernel REGISTER_SPILL rows (VGPR / SGPR spills, bytes per lane) of both. Kernels are keyed by file basename + mangled name."""
import collections, json, os, re, subprocess, sys

CXXFILT = "/opt/rocm/lib/llvm/bin/llvm-cxxfilt"
_cache = {}


def norm(name):
    """Demangled kernel name with RateFrac's JOIN parameter dropped when false (head added it: the mangled names differ from main's)."""
    if name not in _cache:
        d = subprocess.run([CXXFILT, name], capture_output=True, text=True).stdout.strip() or name
        _cache[name] = re.sub(r"(RateFrac<\d+, \d+), false>", r"\1>", d)
    return _cache[name]


def load(p):
    out = {}
    for f in json.load(open(p))["files"]:
        out[os.path.basename(f["input"])] = f
    return out


def kernels(f):
    return {norm(k["name"]): k for k in f.get("kernels", [])}


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    spills = "--spills" in sys.argv
    B, H = load(a[0]), load(a[1])
    print(f"files: base {len(B)}, head {len(H)}; only in base {sorted(set(B) - set(H))}, only in head {sorted(set(H) - set(B))}")
    print("\n## file status (base -> head)")
    for n in sorted(set(B) & set(H)):
        sb = B[n].get("status") or B[n].get("exit_code"); sh = H[n].get("status") or H[n].get("exit_code")
        cb, ch = B[n]["counts"], H[n]["counts"]
        if sb != sh or cb != ch:
            print(f"{n}: {sb} {cb} -> {sh} {ch}")
    print("\n## errors")
    for tag, R in (("base", B), ("head", H)):
        for n, f in sorted(R.items()):
            for k in f.get("kernels", []):
                for x in k["findings"]:
                    if x["severity"] == "error":
                        print(f"[{tag}] {n} {norm(k['name'])[:110]} {x['rule']}")
            for x in f.get("findings", []):
                if x["severity"] in ("error", "incomplete"):
                    print(f"[{tag}] {n} (file) {x['rule']} {x['severity']}: {x['message'][:120]}")
    print("\n## warnings (review) per rule, base -> head; kernels whose count of a rule changed")
    tot = {"base": collections.Counter(), "head": collections.Counter()}
    for tag, R in (("base", B), ("head", H)):
        for n, f in R.items():
            for k in f.get("kernels", []):
                for x in k["findings"]:
                    if x["severity"] == "review":
                        tot[tag][x["rule"]] += 1
    for r in sorted(set(tot["base"]) | set(tot["head"])):
        print(f"{r}: {tot['base'][r]} -> {tot['head'][r]}")
    for n in sorted(set(B) & set(H)):
        kb, kh = kernels(B[n]), kernels(H[n])
        for kn in sorted(set(kb) | set(kh)):
            def cnt(k):
                c = collections.Counter()
                for x in (k or {}).get("findings", []):
                    if x["severity"] in ("review", "error"):
                        c[x["rule"]] += 1
                return c
            cb, ch = cnt(kb.get(kn)), cnt(kh.get(kn))
            if cb != ch or (kn in kb) != (kn in kh):
                print(f"  {n} {kn[:100]}: {'absent' if kn not in kb else dict(cb)} -> {'absent' if kn not in kh else dict(ch)}")
    print("\n## review / error findings by kernel family (file, kernel template name, rule): base -> head; only changed rows")
    def fam(R):
        c = collections.Counter()
        for n, f in R.items():
            for k in f.get("kernels", []):
                base = re.sub(r"^void ", "", norm(k["name"])).split("<")[0]
                for x in k["findings"]:
                    if x["severity"] in ("review", "error"):
                        c[(n, base, x["rule"], x["severity"])] += 1
        return c
    fb, fh = fam(B), fam(H)
    for key in sorted(set(fb) | set(fh)):
        if fb[key] != fh[key]:
            print(f"  {key[0]} {key[1]} {key[2]} ({key[3]}): {fb[key]} -> {fh[key]}")
    if spills:
        print("\n## REGISTER_SPILL rows")
        for tag, R in (("base", B), ("head", H)):
            for n, f in sorted(R.items()):
                for k in f.get("kernels", []):
                    for x in k["findings"]:
                        if x["rule"] == "REGISTER_SPILL":
                            print(f"[{tag}] {n} {norm(k['name'])[:130]}: {x['message']}")


main()
