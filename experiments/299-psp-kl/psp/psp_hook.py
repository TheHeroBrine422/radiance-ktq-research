"""psp_hook (w299): CV-C1 per-survivor block LDLQ inside exllamav3's two-sided block-diagonal LDLQ (ldlq_2hess_blocks), GPU kernel exl3psp.

install(Q, mode, device): mode "psp" = the in-tile search under the input-side block metric (w294 psp2in: V_b = uchol(D_b[pi, pi]), D_b = DL_b DL_b^T the block-LDL
diagonal of the scaled Hessian LDLQ factored, pi = the tensor-core visiting order of one output channel); mode "vI" = the same kernel with V = I (must reproduce
qtf2's codes bit for bit; the identity gate). Everything else of the pipeline (g_scale search, scales, refit, tile CD, block order, C9) is untouched: only the
encoder call of ldlq_2hess_blocks changes. Env PSP_LOG = jsonl of per-LDLQ encode seconds / tiles; PSP_DUMP = dir: the first PSP_DUMP_N batches of every tensor
(tiles in trellis order, V, K) as npz for the CPU cross-check (gate/cpu_ref.py's arrays).
"""
import json, os, time
import torch

PI_TC = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]
_ST = {"mode": None, "enc": None, "Vb": None, "ncall": 0, "tag": ""}


def block_metric_V(H, normalize=True):
    """H (n, n) float32 = the matrix exllamav3's block_ldl factors. -> V (n / 16, 16, 16) float32 upper triangular, V V^T = D_b[pi, pi], D_b = DL_b DL_b^T"""
    n = H.shape[0]; m = n // 16
    L = torch.linalg.cholesky(H.double())
    DL = torch.diagonal(L.reshape(m, 16, m, 16), dim1=0, dim2=2).permute(2, 0, 1)         # (m, 16, 16) lower
    D = DL @ DL.transpose(1, 2)
    pi = torch.tensor(PI_TC, device=H.device)
    M = D[:, pi][:, :, pi]
    P = torch.arange(15, -1, -1, device=H.device)
    V = torch.linalg.cholesky(M[:, P][:, :, P])[:, P][:, :, P]                             # reverse-order Cholesky: upper, V V^T = M
    if normalize: V = V / V.diagonal(dim1=1, dim2=2).square().mean(dim=1).sqrt().view(-1, 1, 1)
    return V.float().contiguous()


def install(Q, mode, device):
    import exl3psp
    assert mode in ("psp", "vI"), mode
    if getattr(Q, "_psp_mode", None) is not None:
        assert Q._psp_mode == mode; return
    enc = exl3psp.Encoder(device, half_mode=True)
    _ST.update(mode=mode, enc=enc)
    orig_bl = Q.block_ldl

    def block_ldl(H, b, quant_args, verbose, debug_info=None):
        if b == 16 and mode == "psp":
            try: _ST["Vb"] = block_metric_V(H)
            except Exception as e:                      # the original handles (retries with damping, CPU fallback)
                _ST["Vb"] = None; print(f"psp: block metric failed ({type(e).__name__}), original path decides", flush=True)
        return orig_bl(H, b, quant_args, verbose, debug_info)
    Q.block_ldl = block_ldl

    ldlq_orig = Q.ldlq_2hess_blocks

    def encode(tiles_perm, aflat, quant_args):
        K = quant_args["K"]; n = tiles_perm.shape[0]
        if mode == "vI": V = torch.eye(16, device=tiles_perm.device).expand(n, 16, 16).contiguous()
        else:
            Vb = _ST["Vb"]
            assert Vb is not None and Vb.shape[0] * 16 >= int(aflat.max()) * 16 + 16, "psp: no block metric captured for this tensor"
            V = Vb[aflat].contiguous()
        dn = os.environ.get("PSP_DUMP")
        if dn and _ST["ncall"] < int(os.environ.get("PSP_DUMP_N", "3")):
            import numpy as np
            os.makedirs(dn, exist_ok=True)
            np.savez(os.path.join(dn, f"{_ST['tag']}-c{_ST['ncall']}.npz"), x=tiles_perm.cpu().numpy(), V=V.cpu().numpy(), K=float(K))
        _ST["ncall"] += 1
        torch.cuda.synchronize(); t0 = time.perf_counter()
        w, i = enc.encode(tiles_perm, V, K)
        torch.cuda.synchronize(); _ST["sec"] += time.perf_counter() - t0; _ST["tiles"] += n
        return w, i

    def ldlq_2hess_blocks(weight, L_in, L_out, quant_args, pb=None):
        """exllamav3-frac ldlq_2hess_blocks (b0052f7c) with the tile encoder call replaced; the schedule / feedback arithmetic is the original's"""
        import math
        from exllamav3.modules.quant.exl3_lib import quantize as QQ
        _ST.update(sec=0.0, tiles=0, ncall=0); t_all = time.perf_counter()
        schedule = quant_args.get("hout_schedule", "group")
        assert schedule in ("group", "diag"), f"hout_schedule {schedule}: group or diag"
        devices = quant_args["devices"]
        for d_ in devices: torch.cuda.synchronize(d_)
        main_stream = QQ.get_quant_stream(devices[0])
        with torch.cuda.stream(main_stream):
            device = L_in.device
            weight = weight.to(device)
            size_k, size_n = weight.shape
            gn, gw = L_out.shape[0], L_out.shape[1]
            assert size_k % 16 == 0 and gw % 16 == 0 and size_n == gn * gw and L_out.shape[2] == gw
            tiles_k, tiles_n, gt = size_k // 16, size_n // 16, gw // 16
            Lk = L_in.clone(); Lk.diagonal().fill_(1.0)
            Lb = L_out.to(device).clone(); Lb.diagonal(dim1=1, dim2=2).fill_(1.0)
            Lb4 = Lb.view(gn, gt, 16, gw)
            F = torch.zeros((size_k, size_n), dtype=torch.float, device=device)
            weight_q = torch.zeros_like(weight)
            encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)
            W4 = weight.view(tiles_k, 16, tiles_n, 16); Q4 = weight_q.view(tiles_k, 16, tiles_n, 16); F4 = F.view(tiles_k, 16, tiles_n, 16)
            F3 = F.view(size_k, gn, gw)
            perm, perm_i = QQ.tensor_core_perm(device), QQ.tensor_core_perm_i(device)
            ar16 = torch.arange(16, device=device); g0 = torch.arange(gn, device=device) * gt
            steps = tiles_k + (gt if schedule == "group" else tiles_n) - 1
            for step, s in enumerate(range(steps - 1, -1, -1)):
                if schedule == "group":
                    lo, hi = max(0, s - (tiles_k - 1)), min(gt - 1, s)
                    cl = torch.arange(lo, hi + 1, device=device); a1 = s - cl
                    a = a1.unsqueeze(0).expand(gn, -1); c = g0.unsqueeze(1) + cl.unsqueeze(0); a_max = s - lo
                else:
                    a_lo, a_hi = max(0, s - (tiles_n - 1)), min(tiles_k - 1, s)
                    a = torch.arange(a_lo, a_hi + 1, device=device); c = s - a; a_max = a_hi
                Wt = W4[a, :, c, :]
                tiles = (Wt + F4[a, :, c, :]).reshape(-1, 256)
                quant_w, quant_i = encode(tiles[:, perm].contiguous(), a.reshape(-1), quant_args)
                quant_w = quant_w[:, perm_i].view(Wt.shape)
                Q4[a, :, c, :] = quant_w
                encoded[a, c] = quant_i.view(*Wt.shape[:-2], 256)
                if s > 0:
                    dE = Wt - quant_w
                    k_hi = a_max * 16 + 16
                    if schedule == "group":
                        R = torch.matmul(dE, Lb4[:, cl]); R = R.permute(1, 2, 0, 3).reshape(-1, size_n)
                        rows = (a1.unsqueeze(1) * 16 + ar16).flatten()
                        F[:k_hi].addmm_(Lk[rows, :k_hi].T, R)
                    else:
                        c_lo, c_hi = s - a_hi, s - a_lo
                        gl = c_lo // gt; ng = c_hi // gt - gl + 1
                        gi, ti = torch.div(c, gt, rounding_mode="floor"), torch.remainder(c, gt)
                        R = torch.zeros((ng, gt, 16, gw), dtype=torch.float, device=device)
                        R[gi - gl, ti] = torch.bmm(dE, Lb4[gi, ti])
                        rows = torch.zeros((ng, gt, 16), dtype=torch.long, device=device)
                        rows[gi - gl, ti] = a.unsqueeze(1) * 16 + ar16
                        A = Lk[rows.view(ng, gw), :k_hi]
                        F3[:k_hi, gl:gl + ng].add_(torch.bmm(A.transpose(1, 2), R.view(ng, gw, gw)).transpose(0, 1))
                if pb and step % 4 == 0: pb.update(min(tiles_k, step * tiles_k // steps))
            for d_ in devices: torch.cuda.synchronize(d_)
        lp = os.environ.get("PSP_LOG")
        if lp:
            with open(lp, "a") as fh:
                fh.write(json.dumps({"tag": _ST["tag"], "mode": mode, "K": quant_args["K"], "tiles": _ST["tiles"], "sec_encode": round(_ST["sec"], 2),
                                     "sec_ldlq": round(time.perf_counter() - t_all, 2)}) + "\n")
        return weight_q, encoded
    Q.ldlq_2hess_blocks = ldlq_2hess_blocks
    Q._psp_mode = mode
    print(f"psp: installed, mode {mode} (kernel exl3psp, half arithmetic)", flush=True)


def set_tag(tag): _ST["tag"] = tag
