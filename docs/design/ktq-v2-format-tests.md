# KTQ-V2: things to test that need a format or kernel change

Started 12-22 from the user's list. **A list of tests, not a decision:** every format change needs the user (and keptn) first. Gains are KL or error at equal size unless noted.

| change | what changes in the file | expected gain (what we know) | decode cost | state / next step |
|---|---|---|---|---|
| **Long window, mad at L20 / L24** | a window field per tensor; same bits a weight | +0.013 to +0.029 bit, about 2-3 % less error at K 2-4 (#270, #347; proxy only) | none measured (x0.98-1.03, #357) | encoder w483 (#470); decode kernels w487 (#474) |
| **f16 codebook `cub` for K 7-9 with bf16 activations** (head, attention, recurrent layers) | a new codebook id; activation type per tensor | +0.06 / +0.08 / +0.31 bit over mul1 at K 7 / 8 / 9 (#463). mad and any int8-valued code stop at ~6.7 effective bits | GEMV at K 7.5-8 equal to mad in the bandwidth-bound head; prefill GEMM ~1.7x the int8 one (#276) | KL on the head w476 (#463); kernels w485 (#472) |
| **IQ8R per tensor** instead of per group or whole trunk | none in the record (IQ8R exists); the plugin must read the scheme per tensor | K 7 -> IQ8R on the whole 27B trunk: error -60 %, KL only -12 to -15 %, +1.16 bpw. Useful for a few tensors, not all | stock int8 kernels; fused gate + up and qkv need both halves in one scheme | w485 (#472), then in the allocation |
| **Activation type per tensor** (int8 or bf16) | a flag per tensor | int8 activations are ~15 % of KL at 7 bpw (25 % on 20 long documents), less at low rates | bf16 GEMM ~1.7x the int8 time, prefill only | w485 (#472); priced apart from the weights |
| **HEPH for MXFP4 experts** | a new record: trellis on the MXFP4 grid + coded exponents | nemochonk, 7 layers: KL 0.929 of KTQ at K 3.5, 1.022 at K 3, 1.180 at K 2 (#451); activations differ between the arms, bf16 test running | unknown on our cards; no kernel exists. Paper: 62 % of native speed decoding to a buffer, 25 % inside the kernel | encoder side w465 (#451); kernel w486 (#473) |
| **Chained tail-biting** (one wrap per n tiles) | start windows from the tile before; an n field | at L16 small: 0.9977 of the error on 19 / 19 tensors, ~0.0017 bit (#349). **At L24 it may decide everything:** closing each ring costs the beam 0.03-0.05 bit (#470) | long chain +0.0 %, n = 4 +1.8 to +3.5 % (emulation) | only worth it bundled with the long window; w487 checks whether L24 changes the gain |
| **Own int8 record:** f32 per output + bf16 per 128 inputs | a new scheme | 7.27 effective bits at 8.125 bpw; ties with IQ8R (#360) | as IQ8R | not needed while IQ8R ties; draft w472 (#458) |
| **Rate buckets for experts** (2-5 a layer) | rate per expert, sorted into buckets | keeps 0.67 / 0.85 / 0.92 / 0.95 of the free per-expert gain at K 3 with 2 / 3 / 4 / 5 buckets | grouped launches per bucket (`ktq-v2-moe-kernels.md`) | after the Qwen4-35B test (#459) |
| **Shared or sign-only input scales for experts** | fewer side planes | +19 to +22 % prefill reported by keptn, no paired KL yet | faster | KL needed |
| **Better trellis structure at mad's cost** | other constants or bit order | GF(2) index +0.018 to +0.034 bit at L16, too slow as shipped | the goal is none | w484 (#471) |

**Order of value per unit of work, as a guess:** long window; f16 codebook + activation type for the few tensors that need > 6.5 bits; HEPH if the bf16 test keeps its lead at >= 3.5 bits; per-tensor IQ8R (little new code); expert buckets; chained tail-biting last.
**One format bump, not five:** the record should get a window length, a chain length, a codebook id and an activation type in one go, all with defaults that mean today's files.
