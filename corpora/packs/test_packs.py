import json, os, tempfile

import packs


def test_registry_and_use():
    reg = json.load(open(packs.REGISTRY))
    ids = [d["id"] for p in reg["packs"].values() for d in p["docs"]]
    assert len(ids) == len(dict.fromkeys(ids)), "a document in two packs"
    with tempfile.TemporaryDirectory() as t:
        r, l = os.path.join(t, "r.json"), os.path.join(t, "l.jsonl")
        json.dump(reg, open(r, "w"))
        assert packs.note_use("hermes-judge1", "w", "p", registry=r, ledger=l) == 1
        assert packs.note_use("hermes-judge1", "w", "p", registry=r, ledger=l) == 2
        lines = [json.loads(x) for x in open(l)]
        assert len(lines) == len(reg["packs"]["hermes-judge1"]["docs"]) and lines[0]["role"] == "judge"
        assert json.load(open(r))["packs"]["hermes-judge1"]["role"] == "judge"
    s = packs.set({"glaive-judge1": 1, "when2call-judge1": 3})
    assert abs(sum(w * len(d) for _, w, d in s) - 1) < 1e-12 and abs(s[1][1] * len(s[1][2]) - 0.75) < 1e-12


if __name__ == "__main__":
    test_registry_and_use(); print("ok")
