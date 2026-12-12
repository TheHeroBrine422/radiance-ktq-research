#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""qad349.py (w349, INDEX #337) = qad347.py (host-offload FTR on qad220's two-card split loop; every w347 guard off unless its flag is given) plus document
interleaving. All flags off = qad347 unchanged (= qad343 / P12's trainer plus qad345's numerics-neutral --trim-cache-gb):

  --streams-in-flight N   keep N documents open: the data plan is qad220's stream plan with V = N streams (stream s owns order[s::N]; each stream trains its
                          documents in sequence, Q positions a window; a document's windows always in order). Every carried state (GDN / conv state, KV
                          cache, position) is parked in host RAM after its window (w225 to_host_state: KV compacted to its valid part) and placed back on
                          the cards when that stream's next window runs. --V must be 1 (P12's) or N.
  --windows-per-step K    with --rotate: each optimizer step takes K windows from K DIFFERENT open streams, round-robin over the streams (consecutive steps
                          rotate across documents), gradients accumulated over the K windows (loss / the step's total scored rows, as qad220 does for any
                          step; no extra card memory: the windows run one after another). Default K = N.
  --rotate                the round-robin regrouping above (without it, --streams-in-flight N is the plain V = N plan: every stream every step).
  --park-host-gb G        host-RAM cap on the parked states (default 40 GiB; box2 has 113 GB, keep >= 20 GB free). Plan-time scheduler: an open document
                          reserves its whole carried state (GDN / conv bytes + KV bytes x its length, from the model's config.json) from the window that opens
                          it until it ends; a stream whose next window would open a document past G waits (skips its turns) until other streams finish
                          documents. A stream inside a document never waits (its state is held anyway). If every candidate would wait, the next stream in
                          rotation runs (logged as forced).
  --mem-floor-gb F        at the start of each step, if MemAvailable < F GiB (default 20) the trainer writes OUT/STOP (it saves at the end of the step and
                          exits; restartable) and logs why.
  --monitor2 NAME=GOLDEN@DOCS.json, --monitor2-len L   an extra per-document monitor run with every fixed eval: each listed document's first L tokens (default
                          4096) -> OUT/mon349-NAME.jsonl (step, KL sums, rows). REPORT ONLY (w349: the 20 LC-A chats; never used to pick a checkpoint or stop).

  --gdn-detach-every C   (lead 12-11, BPTT test) inside a training window, every Gated-DeltaNet layer runs in C-token pieces whose carried recurrent and conv
                          state is DETACHED at each piece boundary: the forward is the same scan (state passed on; rounding-level), only gradient flow through the
                          GDN recurrence is truncated at C tokens; attention still sees and backpropagates over the whole window. 0 = off.
  --attn-detach-every C  the converse: in every full-attention layer, queries of the C-token block j attend to the window's earlier keys / values DETACHED
                          (their gradient cut at C tokens; the forward is the same attention, block-wise, rounding-level); the GDN state gradient still flows
                          over the whole window. 0 = off.

Logs: OUT/stream349.jsonl (per optimizer step: the windows = stream, golden:doc, tokens a..b, corpus tag; open documents; parked host bytes (actual) and the
plan's reserved bytes; park / unpark seconds this step; MemAvailable; RSS), OUT/plan349.json (the regrouped plan summary: steps, windows / step, waits, forced, max
reserved bytes)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "347-ftr-guards"))
import torch
import qad347                     # noqa: E402  (patches qad345 -> qad343 -> qad326 -> qad323 -> qad220)
Q = qad347.Q
GIB = 2 ** 30


def mem_available():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) * 1024
    return 0


def state_bytes_model(model_dir):
    """(KV bytes a position, GDN + conv state bytes a stream) of the whole model from config.json (bf16 KV, fp32 recurrent state, bf16 conv state:
    the formulas of qad220 Trainer.budget_setup summed over both cards)"""
    c = json.load(open(os.path.join(model_dir, "config.json"))); c = c.get("text_config", c)
    lt = c["layer_types"][:c["num_hidden_layers"]]
    na = sum(1 for t in lt if t == "full_attention"); ng = len(lt) - na
    kv = na * 2 * c["num_key_value_heads"] * c["head_dim"] * 2
    gdn = ng * (c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"] * 4
                + (2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + c["linear_num_value_heads"] * c["linear_value_head_dim"]) * (c["linear_conv_kernel_dim"] - 1) * 2)
    return kv, gdn


def rotate_plan(steps, items, K, budget, kv_tok, gdn):
    """regroup a V-stream plan (steps[p][s] = stream s's window at plan step p: [(item, a, b), ...]) into optimizer steps of K windows from K different
    streams, round-robin; each stream's windows keep their order. Host-RAM guard: an open document RESERVES its whole carried state (GDN + KV x its length)
    from the window that opens it (its last segment starts at 0 and does not finish) until it ends; such a window waits when the reservations would exceed
    budget (bytes). Returns (new steps (each a V-list, [] for streams not in the step), summary dict, per new step the reserved bytes)"""
    V = len(steps[0]) if steps else 0
    wins = [[st[s] for st in steps if st[s]] for s in range(V)]
    ptr = [0] * V; res = [0] * V; rr = 0; out = []; model = []; waits = 0; forced = 0; peak = 0

    def after(w, cur):
        """(reservation after window w, does w open a document)"""
        it, a_, b = w[-1]; n = items[it][2]
        if b >= n: return 0, False
        if a_ == 0: return gdn + kv_tok * n, True
        return cur, False

    while any(ptr[s] < len(wins[s]) for s in range(V)):
        pick = []; tent = list(res); last = None
        for k in range(V):
            s = (rr + k) % V
            if ptr[s] >= len(wins[s]): continue
            e, opens = after(wins[s][ptr[s]], tent[s])
            if opens and budget > 0 and sum(tent) - tent[s] + e > budget:
                waits += 1; continue
            pick.append(s); tent[s] = e; last = s
            if len(pick) == K: break
        if not pick:
            s = next((rr + k) % V for k in range(V) if ptr[(rr + k) % V] < len(wins[(rr + k) % V]))
            pick = [s]; tent[s] = after(wins[s][ptr[s]], tent[s])[0]; last = s; forced += 1
        st = [[] for _ in range(V)]
        for s in pick: st[s] = wins[s][ptr[s]]; ptr[s] += 1
        res = tent; rr = (last + 1) % V
        out.append(st); model.append(sum(res)); peak = max(peak, sum(res))
    summ = {"plan_steps_in": len(steps), "opt_steps": len(out), "V": V, "K": K, "windows": sum(len(w) for w in wins), "waits": waits, "forced": forced,
            "budget_gib": budget / GIB, "peak_reserved_gib": peak / GIB, "kv_bytes_per_pos": kv_tok, "gdn_bytes_per_stream": gdn,
            "windows_per_step": {str(n): sum(1 for st in out if sum(1 for x in st if x) == n) for n in range(1, K + 1)}}
    return out, summ, model


GDN_CUT = [0]                     # --gdn-detach-every C
ATTN_CUT = [0]                    # --attn-detach-every C


class _GDNPiece:
    """the Cache surface a Qwen3.5 GatedDeltaNet layer calls, for one C-token piece of a window: the previous piece's conv / recurrent state (detached)
    in, this piece's final state out"""
    def __init__(self, conv, rec): self.conv, self.rec, self.conv_out, self.rec_out = conv, rec, None, None
    def get_conv_state(self, l, state_idx=0): return self.conv
    def get_recurrent_state(self, l, state_idx=0): return self.rec
    def is_recording_past(self, l): return False
    def update_conv_state(self, x, l, conv_kernel_size):
        if self.conv is not None: x = torch.cat([self.conv.to(x.dtype), x], -1)
        self.conv_out = x[:, :, -(conv_kernel_size - 1):]
        return x
    def update_recurrent_state(self, s_, l): self.rec_out = s_


def install_gdn_cut(log):
    """--gdn-detach-every: wrap Qwen3_5GatedDeltaNet.forward (training windows longer than C only; reads, the fixed eval and no-grad prefixes unchanged)"""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    orig = M.Qwen3_5GatedDeltaNet.forward

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kw):
        C = GDN_CUT[0]; n = hidden_states.shape[1]
        if not C or n <= C or cache_params is None or not torch.is_grad_enabled(): return orig(self, hidden_states, cache_params, attention_mask, **kw)
        assert attention_mask is None, "--gdn-detach-every: no padding mask"
        l = self.layer_idx
        conv, rec = cache_params.get_conv_state(l), cache_params.get_recurrent_state(l)
        outs = []
        for s0 in range(0, n, C):
            pc = _GDNPiece(None if conv is None else conv.detach(), None if rec is None else rec.detach())
            outs.append(orig(self, hidden_states[:, s0:s0 + C], pc, None, **kw))
            conv, rec = pc.conv_out, pc.rec_out
        cache_params.next[("conv", l)] = conv.detach().clone()          # = SegCache.update_conv_state / update_recurrent_state of the whole window
        cache_params.next[("rec", l)] = rec.detach()
        return torch.cat(outs, 1)

    M.Qwen3_5GatedDeltaNet.forward = forward
    log(f"qad349 --gdn-detach-every {GDN_CUT[0]}: GDN recurrent + conv state gradient truncated every {GDN_CUT[0]} tokens inside a window (forward unchanged)")


def install_attn_cut(log):
    """--attn-detach-every: qad220.seg_attention block-wise: query block j sees keys / values 0 .. its end, those before the block's start detached"""
    from torch.nn.attention.bias import causal_lower_right
    F = torch.nn.functional
    orig = Q.seg_attention

    def seg_attention(module, q, k, v, attention_mask, dropout=0.0, scaling=None, **kw):
        C = ATTN_CUT[0]; L, S = q.shape[2], k.shape[2]
        if not C or L <= C or not torch.is_grad_enabled(): return orig(module, q, k, v, attention_mask, dropout, scaling, **kw)
        P = S - L; outs = []
        rep = 1 if Q.ATTN_GQA[0] else q.shape[1] // k.shape[1]
        for s0 in range(0, L, C):
            e = min(L, s0 + C)
            kk = torch.cat([k[:, :, :P + s0].detach(), k[:, :, P + s0:P + e]], 2); vv = torch.cat([v[:, :, :P + s0].detach(), v[:, :, P + s0:P + e]], 2)
            if rep > 1: kk, vv = kk.repeat_interleave(rep, 1), vv.repeat_interleave(rep, 1)
            m = None if P + s0 == 0 else causal_lower_right(e - s0, P + e)
            o = F.scaled_dot_product_attention(q[:, :, s0:e], kk, vv, attn_mask=m, is_causal=m is None, scale=scaling, enable_gqa=bool(Q.ATTN_GQA[0]))
            outs.append(o)
        return torch.cat(outs, 2).transpose(1, 2).contiguous(), None

    Q.seg_attention = seg_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS["qad181"] = seg_attention
    log(f"qad349 --attn-detach-every {ATTN_CUT[0]}: attention K / V gradient truncated every {ATTN_CUT[0]} tokens inside a window (forward unchanged)")


class Trainer(qad347.Trainer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        a = self.a
        self.t_park = 0.0; self.t_unpark = 0.0; self.n_park = 0; self.n_unpark = 0
        self.m2 = None
        if a.gdn_detach_every: GDN_CUT[0] = a.gdn_detach_every; install_gdn_cut(self.log)
        if a.attn_detach_every: ATTN_CUT[0] = a.attn_detach_every; install_attn_cut(self.log)
        if a.monitor2:
            nm, _, rest = a.monitor2.partition("="); gd, _, dj = rest.partition("@")
            self.m2 = (nm, Q.D.Gold(gd), [int(x) for x in json.load(open(dj))])
            self.log(f"qad349 --monitor2 {nm}: {len(self.m2[2])} docs of {gd}, first {a.monitor2_len} tokens (report only)")
        if a.streams_in_flight:
            self.log(f"qad349: {a.V} streams in flight, {'rotate ' + str(a.windows_per_step or a.V) + ' windows / step' if a.rotate else 'every stream every step'}; "
                     f"states parked on the host after every window; park cap {a.park_host_gb} GiB (plan model), mem floor {a.mem_floor_gb} GiB")

    def park(self, sid, nxt):
        if not self.a.streams_in_flight: return super().park(sid, nxt)
        t0 = time.time(); h = self.to_host_state(nxt)
        self.t_park += time.time() - t0; self.n_park += 1
        return nxt if h is None else h

    def place(self, st):
        if not self.a.streams_in_flight or not isinstance(st, Q.Parked): return super().place(st)
        t0 = time.time(); out = super().place(st)
        for d_ in dict.fromkeys(self.stu.devs): torch.cuda.current_stream(d_).synchronize()
        self.t_unpark += time.time() - t0; self.n_unpark += 1
        return out

    def parked_bytes(self):
        return sum(b_ for _, _, st in self.states.values() if isinstance(st, Q.Parked) for d_, b_ in self.st_bytes(st).items() if d_.type == "cpu")

    def run_group(self, ss, lr):
        a = self.a
        if not a.streams_in_flight: return super().run_group(ss, lr)
        ma = mem_available()
        if ma < a.mem_floor_gb * GIB:
            open(os.path.join(a.out, "STOP"), "a").close()
            self.log(f"qad349 MEM FLOOR: MemAvailable {ma / GIB:.1f} GiB < {a.mem_floor_gb} GiB at plan step {ss[0]}: STOP written (saves after this step, exits)")
        p0, u0 = self.t_park, self.t_unpark
        out = super().run_group(ss, lr)
        if self.d.rank == 0:
            wins = []
            for s_ in ss:
                for sid, segs in enumerate(self.steps[s_]):
                    for it, sa, sb in segs:
                        gi, i, n = self.C.items[it][:3]
                        wins.append([sid, f"{self.C.g[gi].name}:{i}", sa, sb, n, self.C.tags[gi]])
            rec = {"step": int(ss[-1]) + 1, "windows": wins, "open_docs": len(self.states), "parked_gib": round(self.parked_bytes() / GIB, 3),
                   "reserved_gib": round(MODEL_B[0][ss[-1]] / GIB, 3) if MODEL_B[0] else None, "park_s": round(self.t_park - p0, 3), "unpark_s": round(self.t_unpark - u0, 3),
                   "n_park": self.n_park, "n_unpark": self.n_unpark, "mem_avail_gib": round(mem_available() / GIB, 1),
                   "rss_gib": round(int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / GIB, 2)}
            with open(os.path.join(a.out, "stream349.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        return out

    @torch.no_grad()
    def fixed(self, fe):
        z = super().fixed(fe)
        if self.m2 is not None and self.d.rank == 0:
            nm, g, idx = self.m2; sums, ns = [], []
            for i in idx:
                n = min(self.a.monitor2_len, g.ntok(i))
                kl, m = Q.seg_loss(self.stu, [g], (0, i), 0, n, None)[:2]
                sums.append(round(float(kl), 6)); ns.append(int(m))
            with open(os.path.join(self.a.out, f"mon349-{nm}.jsonl"), "a") as f:
                f.write(json.dumps({"step": int(getattr(self, "_step_no", 0)), "kl": sum(sums) / max(1, sum(ns)), "docs": idx, "sums": sums, "n": ns}) + "\n")
        return z


MODEL_B = [None]
_build_data = Q.build_data


def build_data(a, d, log):
    if not a.streams_in_flight:
        assert not (a.rotate or a.windows_per_step), "--rotate / --windows-per-step need --streams-in-flight"
        return _build_data(a, d, log)
    N = a.streams_in_flight; K = a.windows_per_step or N
    assert a.V in (1, N), f"--streams-in-flight {N}: --V must be 1 or {N} (got {a.V})"
    assert 1 <= K <= N and (a.rotate or K == N), "--windows-per-step K: 1 <= K <= N, and K < N needs --rotate"
    assert a.split_layers and a.free_key and not (a.plan231 or a.plan_ext or a.cont or a.accum > 1 or a.block_frac), \
        "qad349 streams: the w225 split host-offload FTR path on the plain stream plan (no --plan231 / --plan-ext / --cont / --accum / --block-frac)"
    a.V = N
    if not a.rotate: return _build_data(a, d, log)
    kv_tok, gdn = state_bytes_model(a.model)
    orig = Q.D.plan

    def plan(items, order, V, Qn, **kw):
        steps = orig(items, order, V, Qn, **kw)
        new, summ, model = rotate_plan(steps, items, K, a.park_host_gb * GIB, kv_tok, gdn)
        MODEL_B[0] = model
        log(f"qad349 rotate: {summ['plan_steps_in']} plan steps of {V} x {Qn} -> {summ['opt_steps']} optimizer steps of up to {K} windows from different streams "
            f"({json.dumps(summ['windows_per_step'])}); park cap {a.park_host_gb} GiB: waits {summ['waits']}, forced {summ['forced']}, peak reserved "
            f"{summ['peak_reserved_gib']:.2f} GiB (KV {kv_tok} B / position, GDN {gdn / 2**20:.0f} MiB / stream)")
        if d.rank == 0: json.dump(summ, open(os.path.join(a.out, "plan349.json"), "w"))
        return new

    Q.D.plan = plan
    try: return _build_data(a, d, log)
    finally: Q.D.plan = orig


_parser = Q.parser


def parser():
    ap = _parser()
    ap.add_argument("--streams-in-flight", type=int, default=0, help="w349: N documents open (V = N stream plan, states parked on the host between windows)")
    ap.add_argument("--windows-per-step", type=int, default=0, help="w349: with --rotate, K windows from K different streams per optimizer step (default N)")
    ap.add_argument("--rotate", action="store_true", help="w349: round-robin regrouping of the stream plan into K-window optimizer steps")
    ap.add_argument("--park-host-gb", type=float, default=40.0, help="w349: plan-time cap on the modelled parked host bytes (a new document waits)")
    ap.add_argument("--mem-floor-gb", type=float, default=20.0, help="w349: MemAvailable floor; below it the trainer saves and stops (OUT/STOP)")
    ap.add_argument("--monitor2", default=None, help="w349: extra report-only monitor NAME=GOLDEN@DOCS.json (first --monitor2-len tokens each)")
    ap.add_argument("--gdn-detach-every", type=int, default=0, help="w349: truncate the GDN state gradient every C tokens inside a window (0 = off)")
    ap.add_argument("--attn-detach-every", type=int, default=0, help="w349: truncate the attention K / V gradient every C tokens inside a window (0 = off)")
    ap.add_argument("--monitor2-len", type=int, default=4096, help="w349: tokens per --monitor2 document")
    return ap


Q.Trainer, Q.parser, Q.build_data = Trainer, parser, build_data

if __name__ == "__main__":
    Q.main()
