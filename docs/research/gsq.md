# GSQ (Tabesh et al., arXiv 2604.18556, NeurIPS 2026; IST-DASLab/GSQ, Apache-2.0) — notes 2026-12-16

**What it is [Lit].** Post-training *scalar* quantization: per linear, minimise layer-output reconstruction error over a small
symmetric grid (ternary, 2-bit {-2,-1,0,1}·s, n-bit as GPTQ init ± {-2..1} steps) with per-group scales, learning each weight's
grid slot through a Gumbel-Softmax relaxation (init from GPTQ or RTN). Output stays in standard scalar formats (Marlin / vLLM,
and GGUF K-quants: it refines released GGUFs and projects back to the same format). Scales to Kimi-K2.5 (2.13 bpp).
Llama-3.1-Instruct 2.13 bpp, zero-shot avg: GSQ 68.55 (8B) / 75.57 (70B) vs QTIP 69.88 / 77.25, GPTQ 37.5 / 57.4.
Supports Qwen3.5/3.6 dense + MoE wrappers (our 27B's architecture family). Tested on H100; serving needs Hopper / Ampere.

**For us [Interp].**
- **Trellis still wins at equal bits** (it stays below QTIP; our mad trellis ≥ QTIP-class). Its gain over GPTQ is GPTQ's greedy
  rounding; our per-tile Viterbi under the LDLQ proxy already searches the code space exactly per tile, so the core idea does not
  transfer to KTQ codes (trellis bits are path-constrained; a per-weight Gumbel slot does not map to a shift-register bitstream).
- **Where it could matter:** (1) **scalar formats we ship or compare against**: the int8 top level (negligible at 8 bit), 4-bit host
  tables (PLE / embedding; but they have no activation Hessian), **HEPH / MXFP4 experts on DS4.1-F** (GSQ is the strongest scalar
  baseline at 2–3 bit and is MoE-scale); (2) a **competitor data point**: a scalar GSQ 2.13 / 3 bpp of our 27B on the KL judges
  would place scalar SOTA on our frontier (paper / user-facing comparison); (3) the "refine a released checkpoint in its own format"
  framing = our code-side QAD with fixed format.
- Not now; BACKLOG.
