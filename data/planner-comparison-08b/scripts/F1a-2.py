"""c2 (on c1): sequential O3 moment pass at half strength on the INPUT side of the attention writers (suh of o_proj / out_proj), post_attention_layernorm gain at half strength, dt_bias moment shift"""
import torch
from ktqar.wsp import fwsp


def rms(t): return t.pow(2).mean(0).sqrt()


def ratio_(a, b): return torch.where(b.abs() > 0, a / b, torch.ones_like(a))


def seq_pass(ws, docs, max_tokens, suh_mode="moment", suh_strength=1.0, prior=0.1, preserve=False, post_s=0.0, dt_s=0.0, need_post=False, rec=None):
    """one sequential twin pass over the layers.  Per layer: (dt_bias shift) + suh of the attention writer (o_proj / out_proj) from the layer's taps, then a retap for
    the output-energy-preserving svh (preserve) and the post_attention_layernorm moment gain (post_s).  rec: dict that receives what was measured."""
    m = ws.model; dev = ws.dev; prop = fwsp.TwinPropagator(ws, docs, max_tokens)
    rec = rec if rec is not None else {}
    for f in ("mom", "chls", "applied", "svhp", "post", "dt"): rec.setdefault(f, {})
    for l in range(m.NL):
        if dev.type == "cuda": torch.cuda.empty_cache()
        taps = prop.taps(l); pre = f"{m.L}.{l}."
        wr = pre + ("linear_attn.out_proj" if pre + "linear_attn.out_proj" in taps else "self_attn.o_proj"); tp = taps[wr]
        xs, xt = tp.xs, tp.xt
        mom = (rms(xt) / rms(xs).clamp_min(1e-12)).clamp(0.5, 2.0)
        chls = ((xt * xs).sum(0) / (xs * xs).sum(0).clamp_min(1e-20)).clamp(0.5, 2.0)
        rec["mom"][wr], rec["chls"][wr] = mom.cpu(), chls.cpu()
        suh0, svh0 = ws.get_scales(wr)
        if suh_mode == "moment": r = mom.pow(suh_strength)
        elif suh_mode == "chls": r = chls.pow(suh_strength)
        elif suh_mode == "o4":
            V = ws.effective_weight(wr, with_suh=False); rows = torch.arange(len(xs), device=dev)
            s = fwsp.solve_in_diag(xs, [V], [(rows, 1.0, [tp.yt])], suh0, prior)
            r = ratio_(s, suh0.to(dev)).clamp(0.5, 2.0).pow(suh_strength); del V
        else: r = None
        ys_rms = rms(tp.ys) if preserve else None
        del xs, xt
        ka = pre + "linear_attn.in_proj_a"
        if ka in taps:
            name = f"{m.LP}layers.{l}.linear_attn.dt_bias"; dt = ws.get_param(name)
            d = fwsp._dt_shift(taps[ka].ys, taps[ka].yt, dt.to(dev)).cpu(); rec["dt"][name] = d
            if dt_s: ws.set_param(name, dt + dt_s * d)
        if r is not None:
            ws.set_scales(wr, suh=suh0 * r.cpu()); rec["applied"][wr] = r.cpu()
        del taps, tp
        if preserve or post_s or need_post:
            taps = prop.taps(l)
            if preserve:
                mult = (ys_rms / rms(taps[wr].ys).clamp_min(1e-12)).clamp(0.5, 2.0).cpu()
                ws.set_scales(wr, svh=svh0 * mult); rec["svhp"][wr] = mult
            tp = taps[pre + "mlp.up_proj"]; nm = f"{m.LP}layers.{l}.post_attention_layernorm.weight"
            pr = (rms(tp.xt) / rms(tp.xs).clamp_min(1e-12)).clamp(0.5, 2.0).cpu(); rec["post"][nm] = pr
            if post_s: ws.scale_norm(nm, pr.pow(post_s))
            del taps, tp
        prop.advance(l)
    rec["drift"] = prop.drift
    return rec


def edit(ws):
    rec = seq_pass(ws, list(range(0, 400, 10)), 1500, "moment", 0.5, post_s=0.5, dt_s=1.0)
    print(len(rec["applied"]), "suh", len(rec["post"]), "post", len(rec["dt"]), "dt; drift", " ".join(f"{x:.4f}" for x in rec["drift"]))
