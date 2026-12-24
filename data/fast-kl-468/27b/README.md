Predictions of the 27B test as they appear on box2 (`w27/pred.log`: time and hash after each part). State of the blind reads when P1's predictions were written (05:28 UTC): r0067's klF read had landed at 04:34 UTC and klT at 04:51 UTC, **before** the predictions; nobody of w481 opened them. r13g00: no read as of 08:01 UTC.
Final predictions = all finished parts; compared only when the lane has ended.

**Final predictions: parts P1, P2, P3 (142 text documents) and T1 (74 tool-call documents), written on box2 at 10:04:28 UTC on 12-23 (`pred.json`, sha256 976b8546ac1b53f0...; `pred-text.npz` 9412ad9b..., `pred-tools.npz` 20ee3854...).** Committed before any 27B KL was opened for the comparison.
r0067: klF and klT reads on the VM since 04:34 / 04:51 UTC, unopened by w481 (landed before the first prediction). r13g00: still no read. r0013, r0064, r13g05 and w460's doses: known before (PREREG.md).
