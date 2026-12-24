#!/usr/bin/env python3
"""agg481.py STORE SDIR OUT.npz [--specs a.json,b.json] (box2, CPU, ~2 s a level): s arrays -> per-document sums of every form of PREREG.md (nats, NOT divided by the scored rows).
Arrays [level, document] unless noted:  diag, coh, win (64 positions), doc (whole document as one window), layers [level, 24, doc] = diag per layer, d2 [level, 24, doc] squared error.
Student point also: D1 [level, 24, doc] (first order, change against the point), Q_diag / Q_coh / Q_win / Q_doc = second-order form of the change."""
import argparse, json, os
import numpy as np


def forms(S, off, W=64):
    """S [K, NL, T] -> per-document (diag, coh, win, doc, diag per layer)"""
    nd = len(off) - 1; K, NL, T = S.shape; add = lambda v: np.add.reduceat(v, off[:-1], axis=-1)
    lay = add((S ** 2).sum(0) * .5 / K); C = S.sum(1); coh = add((C ** 2).sum(0) * .5 / K); win = np.zeros(nd); doc = np.zeros(nd)
    for i in range(nd):
        c = C[:, off[i]:off[i + 1]]; e = np.arange(0, c.shape[1], W); win[i] = (np.add.reduceat(c, e, axis=1) ** 2).sum() * .5 / K; doc[i] = (c.sum(1) ** 2).sum() * .5 / K
    return lay.sum(0), coh, win, doc, lay


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("sdir"); ap.add_argument("out"); a = ap.parse_args()
    R = json.load(open(f"{a.store}/rows.json")); off = np.asarray(R["offsets"]); K, NL = R["k"], R["layers"]
    names = [n for n in sorted(os.listdir(a.sdir)) if all(os.path.exists(f"{a.sdir}/{n}/L{L:02d}.npz") for L in range(NL))]
    def load(n):
        z = [np.load(f"{a.sdir}/{n}/L{L:02d}.npz") for L in range(NL)]
        return np.stack([x["s"] for x in z], 1).astype(np.float64), np.stack([x["d2"] for x in z]).astype(np.float64)
    P = load("__point")[0] if R["student"] else None; O = {}
    def put(k, v): O.setdefault(k, []).append(v)
    for n in names:
        S, d2 = load(n)
        for k, v in zip(("diag", "coh", "win", "doc", "layers"), forms(S[:K], off)): put(k, v)
        put("d2", np.add.reduceat(d2, off[:-1], axis=1))
        if P is not None:
            D = S - P; put("D1", np.add.reduceat(D[K], off[:-1], axis=1))
            for k, v in zip(("Q_diag", "Q_coh", "Q_win", "Q_doc"), forms(D[:K], off)): put(k, v)
        print(n, flush=True)
    sc = np.load(f"{a.store}/scored.npy"); kl = np.load(f"{a.store}/klrow.npy")
    np.savez(a.out, names=np.array(names), rows=np.add.reduceat(sc.astype(np.int64), off[:-1]), point_kl=np.add.reduceat(kl.astype(np.float64), off[:-1]), part=np.array(R["part"]), category=np.array(R["category"]),
             docs=np.array(R["docs"]), **{k: np.stack(v) for k, v in O.items()})


main()
