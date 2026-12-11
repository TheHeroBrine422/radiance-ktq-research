#!/usr/bin/env python3
"""stateemu346.py (w346 item 1) -- recurrent-state cache rounding for the python read path.
Replaces transformers' qwen3_5 `torch_chunk_gated_delta_rule` (the GDN layers' prefill / segment rule) by FLA's per-token recurrence with the state rounded to f16 / bf16 every
W346_ROUND_EVERY tokens (default 1: a decode step stores the state every token) and at the stored final state. Switch: W346_STATE_ROUND = f16 | bf16 (anything else: untouched);
W346_STATE_ROUND=f32 uses the SAME per-token kernel with no rounding (the control arm: separates the rule change from the rounding). install() must run before the first forward.
Output of every token is computed from the unrounded in-register state (as the decode kernel does); the NEXT token reads the rounded one."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MODE = os.environ.get("W346_STATE_ROUND", ""); EVERY = int(os.environ.get("W346_ROUND_EVERY", "1"))
CODE = {"f32": 0, "f16": 1, "bf16": 2}


def install():
    if MODE not in CODE: return False
    import torch
    import fused_round346 as FR
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    def rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
        o, ht = FR.fused_recurrent_gated_delta_rule_fwd(q=query.contiguous(), k=key.contiguous(), v=value.contiguous(), g=g.contiguous(), beta=beta.contiguous(), scale=query.shape[-1] ** -0.5,
                                                       initial_state=None if initial_state is None else initial_state.float().contiguous(), output_final_state=True,
                                                       use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, state_round=CODE[MODE], round_every=EVERY)
        return o, (ht if output_final_state else None)
    M.torch_chunk_gated_delta_rule = rule
    print(f"w346 stateemu: qwen3_5 GDN rule -> per-token recurrence, state {MODE}, round every {EVERY}", flush=True)
    return True
