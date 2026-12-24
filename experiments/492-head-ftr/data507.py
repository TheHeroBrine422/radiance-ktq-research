"""data507.py (w507, INDEX #492) -- row sets for training / judging the 27B LM head on stored final hidden states.
A RowSet = student states X [N, D] bf16 (host) + the teacher of the same rows: either the bf16 teacher's own final states T (exact KL with the
bf16 head, as w476 / w499 score) or only the golden's top-512 ids / log-probs + tail mass (radiance-kld-top-1; lumps the tail into one bucket,
reads ~1.7 % under the exact KL: diag507.py) + the document of each row and its kind.
Rows = scored positions.  mask "model" (default, user 12-23): golden gen.u8.model = what the assistant writes, without the template's own
tokens (<think>\\n, empty think blocks); "old": the challenge's gen.u8 (board-comparable numbers only)."""
import json, os
import numpy as np, torch

V, D = 248320, 5120
W476 = "/hero/q27/w476"
CALIB = "/data/q27/challenge/golden/calib"
GOLDS = {"calib": CALIB, "tset2": "/hero/q27/queue/ext/gold/tset2"}
REC = np.dtype([("id", "<i4"), ("lp", "<f4")])


class RowSet:
    def __init__(s, name, X, tid, tlp, pt, doc, kinds, doc_ids, T=None):
        s.name, s.X, s.tid, s.tlp, s.pt, s.doc, s.kinds, s.doc_ids, s.T = name, X, tid, tlp, pt, doc, kinds, doc_ids, T
        assert len(X) == len(tid) == len(tlp) == len(pt) == len(doc), (len(X), len(tid), len(pt), len(doc))
        assert T is None or len(T) == len(X)
        s.ndoc = len(kinds)

    def __len__(s): return len(s.X)

    def take(s, ix):
        """a sub-RowSet of rows ix (sorted or not); documents keep their numbering"""
        ix = np.asarray(ix); t = torch.from_numpy(ix)
        return RowSet(s.name, s.X[t], s.tid[ix], s.tlp[ix], s.pt[ix], s.doc[ix], s.kinds, s.doc_ids, None if s.T is None else s.T[t])

    def pin(s):
        s.X = s.X.pin_memory(); s.T = None if s.T is None else s.T.pin_memory(); return s

    def rows(s, a, b, dev):
        """contiguous rows [a, b): (student x, teacher x or None) on dev, no host gather"""
        return s.X[a:b].to(dev, non_blocking=True), None if s.T is None else s.T[a:b].to(dev, non_blocking=True)

    def batch(s, ix, dev):
        """rows ix -> (x, tid, tlp, pt, teacher x or None) on dev"""
        ix = np.asarray(ix); t = torch.from_numpy(ix)
        return (s.X[t].to(dev, non_blocking=True), torch.from_numpy(s.tid[ix]).long().to(dev), torch.from_numpy(s.tlp[ix]).to(dev), torch.from_numpy(s.pt[ix]).to(dev),
                None if s.T is None else s.T[t].to(dev, non_blocking=True))


_GM = {}


def golden_rows(gold, rows):
    if gold not in _GM:
        n = int(json.load(open(f"{gold}/kld.json"))["rows"]); _GM[gold] = (np.memmap(f"{gold}/top.bin", REC, "r", shape=(n, 512)), np.memmap(f"{gold}/rows.f32", np.float32, "r", shape=(n, 3)))
    g, r = _GM[gold]
    t = np.asarray(g[rows]); return np.ascontiguousarray(t["id"]), np.ascontiguousarray(t["lp"]), np.ascontiguousarray(r[rows, 2])


def model_mask(gold): return np.memmap(f"{gold}/gen.u8.model", np.uint8, "r")


def w476_set(sl, level="250", teacher=False, keep=None, mask="model"):
    """w476's stored slices (fit / judge / check) of calib documents: student = LEVEL's trunk (s250 / s400) with the teacher's states beside it;
    teacher=True: the teacher's states as the student (head-only KL).  keep: a json with "keep" = the calib documents allowed (allow507.py)"""
    docs = json.load(open(f"{W476}/sl/slices476.json"))[sl]
    gen = np.memmap(f"{CALIB}/gen.u8", np.uint8, "r")
    rows, doc = [], []
    for k, x in enumerate(docs):
        j = np.nonzero(gen[x["row0"]:x["row0"] + x["tokens"] - 1])[0]
        assert len(j) == x["gen"], (x["doc"], len(j), x["gen"])
        rows.append(x["row0"] + j); doc.append(np.full(len(j), k, np.int32))
    rows, doc = np.concatenate(rows), np.concatenate(doc)
    def st(kind):
        n = int(open(f"{W476}/states/{kind}/{sl}.done").read()); assert n == len(rows), (n, len(rows))
        return torch.from_numpy(np.fromfile(f"{W476}/states/{kind}/{sl}.x", np.int16).reshape(n, D)).view(torch.bfloat16)
    T = st("t"); X = T if teacher else st("s" + level); name = f"w476-{sl}-{'t' if teacher else 's' + level}"
    sel = np.ones(len(rows), bool)
    if mask == "model": sel &= model_mask(CALIB)[rows] > 0; name += "-mm"
    if keep:
        ok = set(json.load(open(keep))["keep"]); sel &= np.isin(np.array([x["doc"] for x in docs])[doc], list(ok)); name += "-keep"
    if not sel.all():
        kd = sorted(set(doc[sel].tolist())); new = np.full(len(docs), -1, np.int32); new[kd] = np.arange(len(kd)); r = torch.from_numpy(np.nonzero(sel)[0])
        X, T, rows, doc, docs = X[r].contiguous(), T[r].contiguous(), rows[sel], new[doc[sel]], [docs[k] for k in kd]
    tid, tlp, pt = golden_rows(CALIB, rows)
    return RowSet(name, X, tid, tlp, pt, doc, [x["type"] for x in docs], [x["doc"] for x in docs], T)


def cache_set(d, sl, mask="model"):
    """w507's own cache (cap507.py): DIR/SET.x (+ DIR/SET.t.x teacher states when captured) + SET.idx.json; targets from each document's golden"""
    n = int(open(f"{d}/{sl}.done").read()); idx = json.load(open(f"{d}/{sl}.idx.json"))
    X = torch.from_numpy(np.fromfile(f"{d}/{sl}.x", np.int16).reshape(n, D)).view(torch.bfloat16)
    T = torch.from_numpy(np.fromfile(f"{d}/{sl}.t.x", np.int16).reshape(n, D)).view(torch.bfloat16) if os.path.exists(f"{d}/{sl}.t.done") else None
    rows = [np.asarray(x["rows"], np.int64) for x in idx]
    sel = np.concatenate([model_mask(GOLDS[x["gold"]])[r] > 0 if mask == "model" else np.ones(len(r), bool) for x, r in zip(idx, rows)])
    parts = [golden_rows(GOLDS[x["gold"]], r) for x, r in zip(idx, rows)]
    tid, tlp, pt = (np.concatenate([p[k] for p in parts])[sel] for k in range(3))
    doc = np.concatenate([np.full(len(r), k, np.int32) for k, r in enumerate(rows)])[sel]
    if not sel.all():
        r = torch.from_numpy(np.nonzero(sel)[0]); X = X[r].contiguous(); T = None if T is None else T[r].contiguous()
    return RowSet(f"cache-{sl}" + ("-mm" if mask == "model" else ""), X, tid, tlp, pt, doc, [x["kind"] for x in idx], [f"{x['gold']}:{x['doc']}" for x in idx], T)


def load(spec):
    """'w476:fit:250[:KEEP.json]' | 'w476:judge:t' (teacher states as the student) | 'cache:DIR:SET[+SET..]' (w507's cache); suffix '@old' = the old mask"""
    spec, _, m = spec.partition("@"); mask = m or "model"; a = spec.split(":")
    if a[0] == "w476": return w476_set(a[1], teacher=True, mask=mask) if a[2] == "t" else w476_set(a[1], a[2], keep=a[3] if len(a) > 3 else None, mask=mask)
    if a[0] == "cache":
        sets = [cache_set(a[1], s, mask) for s in a[2].split("+")]
        if len(sets) == 1: return sets[0]
        off = np.cumsum([0] + [r.ndoc for r in sets[:-1]]); hasT = all(r.T is not None for r in sets)
        return RowSet("cache-" + a[2], torch.cat([r.X for r in sets]), *(np.concatenate([getattr(r, k) for r in sets]) for k in ("tid", "tlp", "pt")),
                      np.concatenate([r.doc + o for r, o in zip(sets, off)]), sum((r.kinds for r in sets), []), sum((r.doc_ids for r in sets), []),
                      torch.cat([r.T for r in sets]) if hasT else None)
    raise ValueError(spec)
