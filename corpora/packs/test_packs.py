import json, os, tempfile

import packs


def test_registry_and_use():
    reg = json.load(open(packs.REGISTRY))
    ids = [d["id"] for p in reg["packs"].values() for d in p["docs"]]
    assert len(ids) == len(dict.fromkeys(ids)), "a document in two packs"
    with tempfile.TemporaryDirectory() as t:
        r, l = os.path.join(t, "r.json"), os.path.join(t, "l.jsonl")
        reg["packs"]["own-tools-judge1"]["uses"] = []                 # the copy starts unread
        json.dump(reg, open(r, "w"))
        assert packs.note_use("own-tools-judge1", "w", "p", registry=r, ledger=l) == 1
        assert packs.note_use("own-tools-judge1", "w", "p", registry=r, ledger=l) == 2
        lines = [json.loads(x) for x in open(l)]
        assert len(lines) == len(reg["packs"]["own-tools-judge1"]["docs"]) and lines[0]["role"] == "judge"
        assert json.load(open(r))["packs"]["own-tools-judge1"]["role"] == "judge"
    assert all(p["role"] == "foreign" for n, p in reg["packs"].items() if n.startswith("when2call"))
    s = packs.set({"glaive-judge1": 1, "own-agent-judge1": 3})
    assert abs(sum(w * len(d) for _, w, d in s) - 1) < 1e-12 and abs(s[1][1] * len(s[1][2]) - 0.75) < 1e-12


if __name__ == "__main__":
    test_registry_and_use(); print("ok")
