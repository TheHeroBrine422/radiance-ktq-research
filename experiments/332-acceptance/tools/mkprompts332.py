#!/usr/bin/env python3
"""mkprompts332.py -- build the fixed public labelled prompt mix (30 prompts x 6 categories) -> data/prompts332.jsonl + data/prompts332.manifest.json

Sources (public, pinned by HF dataset revision, fetched through the datasets-server rows API / hf_hub_download; nothing private):
  code         openai/openai_humaneval (MIT)                  "Complete the following Python function ..." + the HumanEval stub
  math         HuggingFaceH4/MATH-500 (MIT)                   the problem text
  chat         HuggingFaceH4/mt_bench_prompts (Apache-2.0)    first turn only (MT-Bench: writing, roleplay, reasoning, math, coding, extraction, stem, humanities)
  agentic      gorilla-llm/Berkeley-Function-Calling-Leaderboard (Apache-2.0)  BFCL_v3_live_multiple: user request + function schemas as the OpenAI `tools` field
  prose        wikimedia/wikipedia 20231101.en (CC BY-SA)     first ~900 characters of a random article + "Continue ..." instruction
  multilingual CohereLabs/aya_evaluation_suite aya_human_annotated (Apache-2.0)  native-language prompts, 6 languages x 5
Selection: one random.Random("332-<category>") per category over fixed row ranges, so the file is reproducible. usage: python3 -I mkprompts332.py OUTDIR
"""
import json, os, random, sys, time, urllib.error, urllib.request, urllib.parse

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
R = None      # one RNG per category (random.Random("332-<category>")): changing one category never moves another
N = 30


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    for attempt in range(8):
        try:
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except urllib.error.HTTPError as e:      # 429: the rows API rate-limits anonymous clients
            if e.code != 429:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("rows API: too many 429s")


def all_rows(dataset, config, split, total):
    out = []
    for off in range(0, total, 100):
        out += rows(dataset, config, split, off, min(100, total - off))
        time.sleep(1)
    return out


def revision(repo):
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=60) as r:
        return json.load(r)["sha"]


P, man = [], {}

he = all_rows("openai/openai_humaneval", "openai_humaneval", "test", 164)
R = random.Random("332-code")
for r in R.sample(he, N):
    P.append({"category": "code", "src": "humaneval/" + r["task_id"],
              "messages": [{"role": "user", "content": "Complete the following Python function. Return the full function in a code block and briefly explain it.\n\n```python\n" + r["prompt"].rstrip() + "\n```"}]})
man["code"] = ("openai/openai_humaneval", revision("openai/openai_humaneval"))

m5 = all_rows("HuggingFaceH4/MATH-500", "default", "test", 500)
R = random.Random("332-math")
for r in R.sample(m5, N):
    P.append({"category": "math", "src": "math500/" + r["unique_id"], "messages": [{"role": "user", "content": r["problem"]}]})
man["math"] = ("HuggingFaceH4/MATH-500", revision("HuggingFaceH4/MATH-500"))

mt = all_rows("HuggingFaceH4/mt_bench_prompts", "default", "train", 80)
R = random.Random("332-chat")
for r in R.sample(mt, N):
    P.append({"category": "chat", "src": f"mtbench/{r['prompt_id']}/{r['category']}", "messages": [{"role": "user", "content": r["prompt"][0]}]})
man["chat"] = ("HuggingFaceH4/mt_bench_prompts", revision("HuggingFaceH4/mt_bench_prompts"))

bfcl_rev = revision("gorilla-llm/Berkeley-Function-Calling-Leaderboard")
url = f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/{bfcl_rev}/BFCL_v3_live_multiple.json"
with urllib.request.urlopen(url, timeout=120) as r:
    bf = [json.loads(l) for l in r.read().decode().splitlines() if l.strip()]
TYPEMAP = {"dict": "object", "float": "number", "tuple": "array", "int": "integer", "bool": "boolean", "str": "string", "String": "string", "Any": "string", "any": "string"}
VALID = {"string", "number", "integer", "boolean", "array", "object", "null"}


def clean(o):
    """BFCL uses python type names (dict, float, tuple, ...) that radiance's JSON-schema conversion refuses: map them, drop the function if one type stays unknown"""
    if isinstance(o, dict):
        o = dict(o)
        if isinstance(o.get("type"), str):
            o["type"] = TYPEMAP.get(o["type"], o["type"])
            if o["type"] not in VALID:
                raise ValueError(o["type"])
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


pool = []
for x in bf:
    if len(x["question"]) == 1 and len(x["question"][0]) == 1 and len(json.dumps(x["function"])) < 6000:
        try:
            x = dict(x, function=clean(x["function"]))
        except ValueError:
            continue
        pool.append(x)
R = random.Random("332-agentic")
for r in R.sample(pool, N):
    tools = [{"type": "function", "function": f} for f in r["function"]]
    P.append({"category": "agentic", "src": "bfcl_live_multiple/" + r["id"], "messages": r["question"][0], "tools": tools})
man["agentic"] = ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", bfcl_rev)

R = random.Random("332-prose")
for _ in range(N):
    off = R.randrange(0, 6_400_000)
    time.sleep(1)
    r = rows("wikimedia/wikipedia", "20231101.en", "train", off, 1)[0]
    txt = r["text"].strip()
    if len(txt) < 900:
        txt = txt + "\n\n" + rows("wikimedia/wikipedia", "20231101.en", "train", off + 1, 1)[0]["text"].strip()
    cut = txt[:900]
    cut = cut[: cut.rfind(" ")]
    P.append({"category": "prose", "src": f"wikipedia/{r['id']}", "messages": [{"role": "user", "content": "Continue the following encyclopedia text in the same style, for several more paragraphs.\n\n" + cut}]})
man["prose"] = ("wikimedia/wikipedia 20231101.en", revision("wikimedia/wikipedia"))

LANGS = ["arb", "tur", "zho", "por", "tel", "yor"]      # aya language codes (Arabic, Turkish, Chinese, Portuguese, Telugu, Yoruba)
ay = all_rows("CohereLabs/aya_evaluation_suite", "aya_human_annotated", "test", 1000)
byl = {}
for r in ay:
    byl.setdefault(r["language"], []).append(r)
print("aya languages:", {k: len(v) for k, v in byl.items()}, file=sys.stderr)
R = random.Random("332-multilingual")
for lg in LANGS:
    for r in R.sample(byl[lg], 5):
        P.append({"category": "multilingual", "src": f"aya/{lg}/{r['id']}", "messages": [{"role": "user", "content": r["inputs"]}]})
man["multilingual"] = ("CohereLabs/aya_evaluation_suite", revision("CohereLabs/aya_evaluation_suite"))

for i, p in enumerate(P):
    p["id"] = f"{p['category']}-{i % N:02d}"
with open(os.path.join(OUT, "prompts332.jsonl"), "w") as f:
    for p in P:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
json.dump({"seed": 332, "n_per_category": N, "sources": man, "counts": {c: sum(1 for p in P if p["category"] == c) for c in man}}, open(os.path.join(OUT, "prompts332.manifest.json"), "w"), indent=1)
print({c: sum(1 for p in P if p["category"] == c) for c in man})
