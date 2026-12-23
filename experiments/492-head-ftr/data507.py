"""data507.py (w507, INDEX #492) -- row sets for training / judging the 27B LM head on stored final hidden states.
A RowSet = student states X [N, D] bf16 (host) + the bf16 teacher's golden targets of the same rows (top-512 ids / log-probs, tail mass;
radiance-kld-top-1 layout) + the document of each row and its kind.  Rows are scored positions only (the golden's gen mask)."""
import json, os
import numpy as np, torch

V, D = 248320, 5120
W476 = "/hero/q27/w476"
CALIB = "/data/q27/challenge/golden/calib"
REC = np.dtype([("id", "<i4"), ("lp", "<f4")])


class RowSet:
    def __init__(s, name, X, tid, tlp, pt, doc, kinds, doc_ids):
        s.name, s.X, s.tid, s.tlp, s.pt, s.doc, s.kinds, s.doc_ids = name, X, tid, tlp, pt, doc, kinds, doc_ids
        assert len(X) == len(tid) == len(tlp) == len(pt) == len(doc), (len(X), len(tid), len(pt), len(doc))
        s.ndoc = len(kinds)

    def __len__(s): return len(s.X)

    def take(s, ix):
        """a sub-RowSet of rows ix (sorted or not); documents keep their numbering"""
        ix = np.asarray(ix)
        return RowSet(s.name, s.X[torch.from_numpy(ix)], s.tid[ix], s.tlp[ix], s.pt[ix], s.doc[ix], s.kinds, s.doc_ids)

    def batch(s, ix, dev):
        ix = np.asarray(ix)
        x = s.X[torch.from_numpy(ix)].to(dev, non_blocking=True)
        return (x, torch.from_numpy(s.tid[ix]).long().to(dev), torch.from_numpy(s.tlp[ix]).to(dev), torch.from_numpy(s.pt[ix]).to(dev))


_GM = {}


def golden_rows(gold, rows):
    if gold not in _GM:
        n = int(json.load(open(f"{gold}/kld.json"))["rows"]); _GM[gold] = (np.memmap(f"{gold}/top.bin", REC, "r", shape=(n, 512)), np.memmap(f"{gold}/rows.f32", np.float32, "r", shape=(n, 3)))
    g, r = _GM[gold]
    t = np.asarray(g[rows]); return np.ascontiguousarray(t["id"]), np.ascontiguousarray(t["lp"]), np.ascontiguousarray(r[rows, 2])


def w476_set(sl, level="250", teacher=False, keep=None):
    """w476's stored slices (fit / judge / check) of calib documents: student = LEVEL's trunk (s250 / s400), teacher=True: the bf16 teacher's states instead.
    keep: a json with "keep" = the calib documents allowed (allow507.py); the others' rows are dropped"""
    docs = json.load(open(f"{W476}/sl/slices476.json"))[sl]
    gen = np.memmap(f"{CALIB}/gen.u8", np.uint8, "r")
    rows, doc = [], []
    for k, x in enumerate(docs):
        j = np.nonzero(gen[x["row0"]:x["row0"] + x["tokens"] - 1])[0]
        assert len(j) == x["gen"], (x["doc"], len(j), x["gen"])
        rows.append(x["row0"] + j); doc.append(np.full(len(j), k, np.int32))
    rows, doc = np.concatenate(rows), np.concatenate(doc)
    kind = "t" if teacher else "s" + level
    n = int(open(f"{W476}/states/{kind}/{sl}.done").read()); assert n == len(rows), (n, len(rows))
    X = torch.from_numpy(np.fromfile(f"{W476}/states/{kind}/{sl}.x", np.int16).reshape(n, D)).view(torch.bfloat16)
    name = f"w476-{sl}-{kind}"
    if keep:
        ok = set(json.load(open(keep))["keep"]); kd = [k for k, x in enumerate(docs) if x["doc"] in ok]; new = np.full(len(docs), -1, np.int32); new[kd] = np.arange(len(kd))
        r = np.nonzero(new[doc] >= 0)[0]; X, rows, doc, docs, name = X[torch.from_numpy(r)], rows[r], new[doc[r]], [docs[k] for k in kd], name + "-keep"
    tid, tlp, pt = golden_rows(CALIB, rows)
    return RowSet(name, X, tid, tlp, pt, doc, [x["type"] for x in docs], [x["doc"] for x in docs])


GOLDS = {"calib": CALIB, "tset2": "/hero/q27/queue/ext/gold/tset2"}


def cache_set(d, sl):
    """w507's own cache (cap507.py): DIR/SET.x + SET.idx.json; targets from each document's golden"""
    n = int(open(f"{d}/{sl}.done").read()); idx = json.load(open(f"{d}/{sl}.idx.json"))
    X = torch.from_numpy(np.fromfile(f"{d}/{sl}.x", np.int16).reshape(n, D)).view(torch.bfloat16)
    parts = [golden_rows(GOLDS[x["gold"]], np.asarray(x["rows"], np.int64)) for x in idx]
    tid, tlp, pt = (np.concatenate([p[k] for p in parts]) for k in range(3))
    doc = np.concatenate([np.full(len(x["rows"]), k, np.int32) for k, x in enumerate(idx)])
    return RowSet(f"cache-{sl}", X, tid, tlp, pt, doc, [x["kind"] for x in idx], [f"{x['gold']}:{x['doc']}" for x in idx])


def load(spec):
    """'w476:fit:250[:KEEP.json]' | 'w476:judge:t' (teacher states) | 'cache:DIR:SET[+SET..]' (w507's own cache, cap507.py)"""
    a = spec.split(":")
    if a[0] == "w476": return w476_set(a[1], teacher=True) if a[2] == "t" else w476_set(a[1], a[2], keep=a[3] if len(a) > 3 else None)
    if a[0] == "cache":
        sets = [cache_set(a[1], s) for s in a[2].split("+")]
        if len(sets) == 1: return sets[0]
        off = np.cumsum([0] + [r.ndoc for r in sets[:-1]])
        return RowSet("cache-" + a[2], torch.cat([r.X for r in sets]), *(np.concatenate([getattr(r, k) for r in sets]) for k in ("tid", "tlp", "pt")),
                      np.concatenate([r.doc + o for r, o in zip(sets, off)]), sum((r.kinds for r in sets), []), sum((r.doc_ids for r in sets), []))
    raise ValueError(spec)
