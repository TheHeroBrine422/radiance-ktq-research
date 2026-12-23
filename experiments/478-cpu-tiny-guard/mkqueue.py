# SPDX-License-Identifier: GPL-3.0-or-later
"""mkqueue.py > queue.txt: Pythia-14M first (cheap: every arm, both rates, 16 seeds), then llama-68m in rounds, so that
partial results are balanced over arms."""
ARMS = ["base", "nohout", "noscaledh", "nopsp", "norefit", "houtswap", "badperm", "reduced", "dampx4", "dampx025"]
for seed in range(1, 17):
    for K in ("2.5", "4"):
        for a in ARMS: print("pythia-14m", a, K, seed)
for lo, hi, K, arms in ((1, 8, "2.5", ARMS[:8]), (9, 16, "2.5", ARMS[:5]), (1, 8, "4", ARMS[:5]), (1, 8, "2.5", ARMS[8:])):
    for seed in range(lo, hi + 1):
        for a in arms: print("llama-68m", a, K, seed)
