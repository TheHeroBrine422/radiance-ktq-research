# 27B: is the miss a bug or real? (w481, #468; 12-23, before the run)
**Same documents, same arithmetic:** the 58 text documents of gradient part P1 (46,675 tokens), statistics documents, no judge slice. One forward sweep, one layer on the card at a time, seven streams side by side: the bf16 teacher (recomputed: main27 deleted its stored states), the root, and changes on the root's codes. KL on scored rows with the bf16 head, as in the gradient pass.

**Already known, no card:** (a) half the first-order sum over all layers / real KL on P1 = **0.98 [0.94, 1.01]** (P1-P3: 0.94, tool calls 0.87; the 2B's dial 1.05). So the exact-KL gradient and the layers' errors fit together at the root.
Stored estimates on P1 alone, % of the root's KL:
| change | first order D1 | second order, 64 window / document | D2win | D2doc |
|---|---|---|---|---|
| r13g05 | -6.62 | +6.70 / +6.44 | +0.08 | -0.18 |
| r0064 | -8.91 | +13.57 / +11.90 | +4.66 | +2.99 |

**Streams:** root; r13g05; r0064; and r13g05's scales moved linearly by t = +1/4 and t = -1/4 (f32, no rounding). KL(t) = KL(0) + a t + b t^2: **a = 2 (KL(+1/4) - KL(-1/4)), b = 8 (KL(+1/4) + KL(-1/4) - 2 KL(0))**, both as % of KL(0).

**Reading (fixed now)**
1. **Port check:** the root's KL per document equals the gradient pass's (within 1 % pooled). If not: stop, bug.
2. **Documents:** if D2win is within 1 % of the real KL here for both changes, the miss was which documents, or too few.
3. Otherwise **a against D1 = -6.62:** within 25 % or 2 standard errors = the gradient is right, no port bug in it. D1 was taken at the full step, so it holds a little of the layers' own curvature. Outside = bug in the first-order path, or a step too large even inside one layer.
4. **b against +6.70 / +6.44:** if b is right too but the real KL at t = 1 is not a + b, the full step is too large for any second-order form. If b is clearly smaller, the second-order FORM is wrong (it keeps only the Fisher part and leaves out how the network bends), or its sampled-label gradient has a bug: the same code path gives both gradients, so 3 would clear most of that.
Errors: bootstrap over documents of the difference estimate - real, both on the same documents.
