# 333 — KTQ-V2 MoE kernel design sketch: per-expert K (B17) (w333, 12-10)

Design only (no GPU). The design doc: `docs/design/ktq-v2-moe-kernels.md`.

Model runs behind its §3 (VM, CPU, ~1.5 min), on w264's usage model (`rad-local/papers/runs/2026-12-04-v4/diag-crossarea/kclasses.py`):
- `buckets.py` → `buckets.txt`: 1–5 K buckets per layer and "top" buckets (4 / 8 / 16 most-used experts): share of the free per-expert
  gain kept, expert bytes read a routed token, top − bottom bucket K.
- `bytesread.py` → `bytesread.txt`: the same for free / 2–4 classes at K̄ 2.5–4, distinct K values a layer needs, bytes of the hot set.

Rerun: `python3 -I buckets.py data/keptn-hy4/prof.json > buckets.txt`; `python3 -I bytesread.py data/keptn-hy4/prof.json > bytesread.txt`
(paths relative to the repo root; input = keptn's hy4-flash expert profile, 24M prefill tokens).
Caveat: usage-only model (loss ∝ usage · 4^−K at equal file bytes); RT-D3 says it over-predicts the absolute gain 3–7×.
