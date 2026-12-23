# 459 rules (w473; written 12-22 4:05 AM CT, before any quantised level was read)

- **Question:** do the finished-code settings (scale refit, swj gate strength, C9 strengths) that help the dense 27B / 2B also help, or at least not hurt, Qwen4-35B-A3B at uniform K 2.5 and K 4?
- **Slice:** `picks473.json` (230 calib documents; a selection slice, not held out). Scored rows = what the model writes itself. Statistic: change of the pooled KL against `on-0-0_0_0` of the same K, paired bootstrap over documents, 95 %; also per text type and for even / odd documents.
- **Codes are fixed:** every arm of a K is the same container with other suh / svh. `arm473.py` checks the records against the level once and logs which tensors each arm changes.
- **Floors:** (a) bf16 re-read, same settings; (b) bf16 re-read at 1,024-token steps; (c) one level read twice; (d) jitter arms `-j1`, `-j2`: every output scale moved by -1 / 0 / +1 f16 step at random. (d) is what a scale change does by re-rolling the routing alone:
  an effect smaller than the larger |change| of the two jitter arms is "unresolved", whatever its interval.
- **Arms per K, in order:** `on-0-0_0_0`, its repeat, j1, j2 | `off-0`, `on-none`, `off-none` | gate 0.5, 1.0; 1.5 only if 1.0 is below 0.5 | C9 one family at a time: attn_o -1 / 1, gdn_out 1 / 1.5 / 3, down (experts + shared) -1 / 1.
- **Labels:** pass = interval excludes 0, both halves agree, larger than (d). A default is called safe "everywhere" only if it is not worse beyond (d) at both K here and on the 27B.
- **Best set (last arm per K):** per family the alpha with the lowest pooled KL, 0 unless it beats 0 by more than (d); the gate value by the same rule; refit by the lower pooled KL. It is a pick on the slice it is read on: labelled so.
