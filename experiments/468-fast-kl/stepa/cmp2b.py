#!/usr/bin/env python3
"""cmp2b.py NEW.npz OLD.npz (box2, CPU) -- dial27.py on the 2B against dial2c.py's stored numbers, same documents, uniform K 2.5.  Exit 1 unless KL agrees within 0.5 % and the matrix sums within 3 % of their size (relative RMS)."""
import sys
import numpy as np
a, b = (np.load(p, allow_pickle=True) for p in sys.argv[1:3]); ib = {k: i for i, k in enumerate(b["keys"].tolist())}; db = {str(d): i for i, d in enumerate(b["doc"].tolist())}; c = [db[str(d)] for d in a["doc"].tolist()]; X, Y = a["K"], b["K"][[ib[k] for k in a["keys"].tolist()]][:, c]
e = np.sqrt(((X - Y) ** 2).sum() / (Y ** 2).sum()); k = abs(a["kl"].sum() / b["kl"][c].sum() - 1); print(f"{len(c)} documents: KL {a['kl'].sum():.4f} / {b['kl'][c].sum():.4f} ({100 * k:.2f} % apart), matrix sums relative RMS {100 * e:.2f} %, correlation {np.corrcoef(X.ravel(), Y.ravel())[0, 1]:.5f}, totals {X.sum():.3f} / {Y.sum():.3f}"); sys.exit(not (k < .005 and e < .03))
