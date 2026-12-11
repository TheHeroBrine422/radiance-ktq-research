#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""repos342.py [REPO_ID ...] (colo) -- w342: long-code / long-technical candidates of the long-document judge slice LD from PUBLIC git repositories (shallow clones under /data/xgap/w342/repos):
the files of a repo (or of chosen sub-directories) in path order, each as "# <path>\\n<content>" joined by a blank line (the calib code format, repo-level), cut at a file boundary into blocks of <= 250k Qwen3.8 tokens;
a block needs >= 65,536 tokens. At most `blocks` blocks per repo (disjoint, consecutive). Licence = the LICENSE file's family (screened: MIT / Apache-2.0 / BSD / ISC / PostgreSQL / PSF / CC-BY / GFDL only).
Output /data/xgap/w342/cand/repo--<id>[-bN].jsonl + stats; same record layout as collect342.py (select342.py reads both)."""
import hashlib, json, os, re, subprocess, sys, time
sys.path.insert(0, "/data/xgap/code/xgap"); os.environ.setdefault("XGAP_ROOT", "/data/xgap/v1")
from common import tok, has_special, norm_hash
TK = tok(); CAP = 250000; LO = 65536
R = "/data/xgap/w342/repos"; OUT = "/data/xgap/w342/cand"; os.makedirs(R, exist_ok=True); os.makedirs(OUT, exist_ok=True)
PY = (".py", ".pyi"); JS = (".js", ".mjs", ".ts", ".tsx", ".jsx"); C_ = (".c", ".h"); CPP = (".c", ".h", ".cc", ".cpp", ".hpp", ".hh", ".cxx", ".ipp")
# id: (url, subdirs, exts, max_blocks, category, cell, language)
REPOS = {
 "httpx": ("encode/httpx", [], PY, 1, "code", "long-code", "python"), "jinja": ("pallets/jinja", [], PY, 1, "code", "long-code", "python"),
 "alembic": ("sqlalchemy/alembic", ["alembic"], PY, 1, "code", "long-code", "python"), "marshmallow": ("marshmallow-code/marshmallow", [], PY, 1, "code", "long-code", "python"),
 "typer": ("fastapi/typer", [], PY, 1, "code", "long-code", "python"),
 "regex": ("rust-lang/regex", [], (".rs",), 1, "code", "long-code", "rust"), "axum": ("tokio-rs/axum", [], (".rs",), 1, "code", "long-code", "rust"),
 "serde": ("serde-rs/serde", [], (".rs",), 1, "code", "long-code", "rust"),
 "gin": ("gin-gonic/gin", [], (".go",), 1, "code", "long-code", "go"), "chi": ("go-chi/chi", [], (".go",), 1, "code", "long-code", "go"),
 "testify": ("stretchr/testify", [], (".go",), 1, "code", "long-code", "go"), "mux": ("gorilla/mux", [], (".go",), 1, "code", "long-code", "go"),
 "zod": ("colinhacks/zod", [], JS, 1, "code", "long-code", "typescript"), "fastify": ("fastify/fastify", [], JS, 1, "code", "long-code", "javascript"),
 "axios": ("axios/axios", ["lib", "test"], JS, 1, "code", "long-code", "javascript"), "got": ("sindresorhus/got", [], JS, 1, "code", "long-code", "typescript"),
 "libuv": ("libuv/libuv", [], C_, 1, "code", "long-code", "c"), "jq": ("jqlang/jq", ["src"], C_, 1, "code", "long-code", "c"), "lz4": ("lz4/lz4", ["lib", "programs", "tests"], C_, 1, "code", "long-code", "c"),
 "nlohmann-json": ("nlohmann/json", ["include", "single_include", "tests/src"], CPP, 1, "code", "long-code", "c++"), "fmt": ("fmtlib/fmt", [], CPP, 1, "code", "long-code", "c++"),
 "gson": ("google/gson", [], (".java",), 1, "code", "long-code", "java"), "joda-time": ("JodaOrg/joda-time", [], (".java",), 1, "code", "long-code", "java"),
 "sinatra": ("sinatra/sinatra", [], (".rb",), 1, "code", "long-code", "ruby"), "rack": ("rack/rack", [], (".rb",), 1, "code", "long-code", "ruby"),
 "mathlib4": ("leanprover-community/mathlib4", ["Mathlib/NumberTheory", "Mathlib/Analysis/SpecialFunctions", "Mathlib/Topology/Algebra"], (".lean",), 3, "math", "math-tech", "lean"),
 "stacks": ("stacks/stacks-project", [], (".tex",), 3, "math", "math-tech", "latex"),
 "rust-book": ("rust-lang/book", ["src"], (".md",), 1, "technical", "math-tech", "markdown"), "rust-reference": ("rust-lang/reference", ["src"], (".md",), 1, "technical", "math-tech", "markdown"),
 "cpython-doc": ("python/cpython", ["Doc/library"], (".rst",), 2, "technical", "math-tech", "rst"),
 "k8s-docs": ("kubernetes/website", ["content/en/docs/concepts", "content/en/docs/tasks"], (".md",), 2, "technical", "math-tech", "markdown"),
 "postgres-docs": ("postgres/postgres", ["doc/src/sgml"], (".sgml",), 2, "technical", "math-tech", "sgml"),
}
SKIP_DIR = re.compile(r"(^|/)(node_modules|vendor|third_party|thirdparty|dist|build|\.git|\.github|target|__pycache__|testdata|test_data|fixtures|snapshots|examples?/data|generated|gen|locale|po|translations?|i18n|l10n|ja|zh|ko|fr|de|es|ru|pt|it|pl|tr|vi|uk|id|zh-cn|zh-tw|bs|hi|no|cs|nl|sv)(/|$)")
SKIP_FILE = re.compile(r"(\.min\.|\.lock$|package-lock|\.pb\.go$|_generated|\.d\.ts$|\.snap$|\.map$|swagger|\.bundle\.|_pb2|\.svg$)")
LIC = [("MIT", r"MIT License|Permission is hereby granted, free of charge"), ("Apache-2.0", r"Apache License|Version 2\.0, January 2004"), ("BSD", r"Redistribution and use in source and binary forms"),
       ("ISC", r"ISC License|Permission to use, copy, modify, and/or distribute"), ("PostgreSQL", r"PostgreSQL"), ("PSF", r"PYTHON SOFTWARE FOUNDATION|PSF LICENSE"), ("CC-BY-4.0", r"Creative Commons Attribution 4\.0"),
       ("GFDL", r"GNU Free Documentation License"), ("CC-BY-SA", r"Creative Commons Attribution-ShareAlike|CC BY-SA")]


def licence(d):
    for n in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "LICENSE-MIT", "LICENCE", "license", "LICENSE.rst", "COPYING.txt", "LICENSE-APACHE", "COPYRIGHT"):
        p = os.path.join(d, n)
        if os.path.exists(p):
            t = open(p, errors="replace").read()[:6000]
            for name, rx in LIC:
                if re.search(rx, t): return name, n
    return None, None


def clone(rid, repo):
    d = f"{R}/{rid}"
    if not os.path.isdir(d + "/.git"):
        r = subprocess.run(["git", "clone", "--depth", "1", "--quiet", f"https://github.com/{repo}.git", d], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode: print("clone failed", rid, r.stderr[:200]); return None
    sha = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return d, sha


def files(d, subs, exts):
    roots = [os.path.join(d, s) for s in subs] if subs else [d]
    out = []
    for root in roots:
        for dp, dn, fn in os.walk(root):
            dn[:] = sorted(x for x in dn if not x.startswith("."))
            rel = os.path.relpath(dp, d)
            if SKIP_DIR.search(rel + "/"): continue
            for f in sorted(fn):
                if not f.endswith(exts) or SKIP_FILE.search(f): continue
                p = os.path.join(dp, f)
                try: sz = os.path.getsize(p)
                except OSError: continue
                if sz == 0 or sz > 600_000: continue
                out.append(os.path.relpath(p, d))
    return sorted(set(out), key=lambda p: (not os.path.basename(p).lower().startswith("readme"), p))


def blocks(d, fl, maxb):
    cur, curn, res = [], 0, []
    for p in fl:
        try: t = open(os.path.join(d, p), encoding="utf-8").read()
        except Exception: continue
        if has_special(t) or "\x00" in t: continue
        piece = f"# {p}\n{t.rstrip()}"
        n = len(TK(piece + "\n\n", add_special_tokens=False)["input_ids"])
        if n > CAP: continue
        if curn + n > CAP:
            res.append(cur); cur, curn = [], 0
            if len(res) >= maxb: break
        cur.append(piece); curn += n
    if cur and len(res) < maxb: res.append(cur)
    return res


for rid in (sys.argv[1:] or list(REPOS)):
    repo, subs, exts, maxb, cat, cell, lang = REPOS[rid]
    if os.path.exists(f"{OUT}/repo--{rid}.stats.json"): continue
    c = clone(rid, repo)
    if not c: continue
    d, sha = c; lic, licf = licence(d); fl = files(d, subs, exts); t0 = time.time()
    if not lic: print(rid, "no recognised licence file: skipped"); json.dump({"rid": rid, "skipped": "licence"}, open(f"{OUT}/repo--{rid}.stats.json", "w")); continue
    recs = []
    for k, b in enumerate(blocks(d, fl, maxb)):
        prompt = "\n\n".join(b); n = len(TK(prompt, add_special_tokens=False)["input_ids"])
        offs = []; o = 0
        for piece in b: offs.append(o); o += len(piece) + 2
        if n < LO: continue
        h = norm_hash(prompt)
        recs.append({"oid": f"ld-repo-{rid}-b{k}-{h[:8]}", "source": f"github/{repo}", "src_id": f"repo--{rid}", "category": cat, "cell": cell, "kind": "text", "tokens": n, "tokens_orig": n, "cut": False, "lic": lic, "lang": lang,
                     "dataset": f"https://github.com/{repo}", "config": subs or None, "revision": sha, "extra": {"files": len(b), "block": k, "licence_file": licf, "file_offsets": offs}, "prompt": prompt})
    with open(f"{OUT}/repo--{rid}.jsonl.part", "w") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(f"{OUT}/repo--{rid}.jsonl.part", f"{OUT}/repo--{rid}.jsonl")
    json.dump({"rid": rid, "repo": repo, "sha": sha, "lic": lic, "files": len(fl), "blocks": [r["tokens"] for r in recs], "seconds": round(time.time() - t0)}, open(f"{OUT}/repo--{rid}.stats.json", "w"))
    print(rid, repo, lic, len(fl), "files ->", [r["tokens"] for r in recs], flush=True)
