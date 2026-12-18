"""exl3psp (w299): GPU psp (CV-C1) trellis encoder for exllamav3's tensor-core tiles. See psp_kernel.cuh.
load(): builds the extension next to this file (torch cpp_extension, HIP / CUDA; needs exllamav3.util.cuda_flags, the stub on dad1 is enough).
Encoder(half_mode, a, b): half_mode = qtf2's arithmetic (production-compatible; V = I == qtf2), else the CPU kernel's float arithmetic (cb units, int8 table)."""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_ext = None


def load(verbose=False):
    global _ext
    if _ext is not None: return _ext
    from torch.utils import cpp_extension as C
    from exllamav3.util import cuda_flags as F
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(HERE, "build"))
    hip = bool(torch.version.hip)
    d = ["-ffp-contract=off"] + [f"-D{x}" for x in os.environ.get("PSP_DEFS", "").split()]       # PSP_NOUPD: timing-only build (output invalid)
    cflags, cuda = ["-O3"], F.cuda_cflags(cuda_home=C.CUDA_HOME, hip=hip) + d
    extra = []
    if hip:
        assert os.environ.get("PYTORCH_ROCM_ARCH"), "set PYTORCH_ROCM_ARCH (gfx1201)"
        F.use_rocm_sdk_devel(C)
        src = os.environ.get("EXL3_EXT_SRC")
        if src:
            inc = F.hip_include_flags(src); cflags += inc; cuda += inc
        F.patch_hip_ninja_file_writer(C)
    nm = "exl3psp" + "".join("_" + x.lower() for x in os.environ.get("PSP_DEFS", "").split())
    _ext = C.load(name=nm, sources=[f"{HERE}/psp_bind.cu"], extra_include_paths=[HERE] + extra, extra_cflags=cflags, extra_cuda_cflags=cuda, verbose=verbose)
    return _ext


def hash_values(a, b):
    """the 65536 mad-hash codebook values as the kernels produce them (half), and the int8 q of each state"""
    s = np.arange(65536, dtype=np.uint64)
    h = ((s * a + b) % (1 << 32)).astype(np.uint32) & np.uint32(0x3F3F3F3F)
    q = sum(((h >> (8 * k)) & 0xFF).astype(np.int64) for k in range(4)) - 126
    s4 = np.float32(4.0) * np.uint16(0x1EEE).view(np.float16).astype(np.float32)
    return (q.astype(np.float32) * s4).astype(np.float16), q.astype(np.int8), float(s4)


def frac_mask(n):
    return sum(1 << i for i in range(16) if ((i + 1) * n) // 16 - (i * n) // 16)


def ka_mask(K):
    """(KA, MASK) of a bitrate K = KA + n / 16 (n even); integer K: MASK 0"""
    ka = int(K); n = round((K - ka) * 16)
    assert abs((K - ka) * 16 - n) < 1e-9 and n % 2 == 0, K
    return ka, (frac_mask(n) if n else 0)


class Encoder:
    def __init__(self, device, half_mode=True, a=0xd0474b, b=0x2545F491, max_scratch_gb=3.0):
        self.ext = load(); self.dev = torch.device(device); self.half = half_mode; self.max_gb = max_scratch_gb
        vh, vq, s4 = hash_values(a, b)
        self.lut_h = torch.from_numpy(vh.view(np.int16).copy()).to(self.dev).view(torch.float16)
        self.lut_q = torch.from_numpy(vq.copy()).to(self.dev)
        self.s4 = s4; self._scr = {}

    def scratch(self, KA, n):
        nmax = 65536 >> KA
        per = nmax * (16 + 256 + 256)                    # cx 2 x 8 B, hist 256 B, pend 2 x 32 x 4 B per node
        slices = int(max(1, min(n, self.max_gb * 2 ** 30 // per)))
        k = (KA, slices)
        if k not in self._scr:
            self._scr.clear(); torch.cuda.empty_cache()
            self._scr[k] = (torch.empty((slices, 2 * nmax), dtype=torch.int64, device=self.dev), torch.empty((slices, 256 * nmax), dtype=torch.uint8, device=self.dev),
                            torch.empty((slices, 64 * nmax), dtype=torch.float32, device=self.dev))
        return self._scr[k]

    def encode(self, tiles, V, K):
        """tiles (n, 256) float32 in the tensor-core order (qtf2's input; HALF: sd-1 units, FLOAT: cb units x / qs), V (n, 16, 16) float32 upper triangular in the
        slot visiting order (HALF: any positive scale; FLOAT: V * qs). -> (values (n, 256) float32 as qtf2 returns them, indices (n, 256) int16)"""
        KA, MASK = ka_mask(float(K)); n = tiles.shape[0]
        tiles = tiles.contiguous(); V = V.contiguous()
        out_v = torch.empty_like(tiles); out_i = torch.empty(tiles.shape, dtype=torch.int16, device=tiles.device)
        cx, hist, p = self.scratch(KA, n)
        self.ext.psp_encode(tiles, V, self.lut_h, self.lut_q, out_v, out_i, cx, hist, p, KA, MASK, self.half)
        return out_v, out_i
