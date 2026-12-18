// exl3psp binding: psp_encode(tiles, V, lut_h, lut_q, out_vals, out_idx, scratch..., KA, MASK, half_mode)
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "psp_kernel.cuh"

void psp_encode(at::Tensor tiles, at::Tensor V, at::Tensor lut_h, at::Tensor lut_q, at::Tensor out_vals, at::Tensor out_idx,
                at::Tensor scr_cx, at::Tensor scr_hist, at::Tensor scr_p, int64_t KA, int64_t MASK, bool half_mode)
{
    const at::cuda::OptionalCUDAGuard guard(tiles.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(tiles.dim() == 2 && tiles.size(1) == 256 && tiles.scalar_type() == at::kFloat && tiles.is_contiguous(), "psp: tiles (n, 256) float");
    TORCH_CHECK(V.dim() == 3 && V.size(0) == tiles.size(0) && V.size(1) == 16 && V.size(2) == 16 && V.scalar_type() == at::kFloat && V.is_contiguous(), "psp: V (n, 16, 16) float");
    TORCH_CHECK(KA >= 1 && KA <= 6, "psp: KA 1..6");
    const int64_t nmax = 65536 >> KA;
    const int64_t n = tiles.size(0);
    const int64_t slices = scr_hist.size(0);
    TORCH_CHECK(scr_hist.size(1) == 256 * nmax && scr_cx.size(0) == slices && scr_cx.size(1) == 2 * nmax && scr_p.size(0) == slices && scr_p.size(1) == 64 * nmax, "psp: scratch shape for KA");
    for (int64_t b = 0; b < n; b += slices)
    {
        const int bs = (int) std::min(slices, n - b);
        const float* xp = (const float*) tiles.data_ptr() + 256 * b;
        const float* vp = (const float*) V.data_ptr() + 256 * b;
        float* ov = (float*) out_vals.data_ptr() + 256 * b;
        uint16_t* oi = (uint16_t*) out_idx.data_ptr() + 256 * b;
        if (half_mode)
            psp_kernel<true><<<bs, PSP_NT, 0, stream>>>(xp, vp, (const half*) lut_h.data_ptr(), (const int8_t*) lut_q.data_ptr(), ov, oi,
                (uint2*) scr_cx.data_ptr(), (uint8_t*) scr_hist.data_ptr(), (float*) scr_p.data_ptr(), (int) KA, (uint32_t) MASK, (int) nmax, bs);
        else
            psp_kernel<false><<<bs, PSP_NT, 0, stream>>>(xp, vp, (const half*) lut_h.data_ptr(), (const int8_t*) lut_q.data_ptr(), ov, oi,
                (uint2*) scr_cx.data_ptr(), (uint8_t*) scr_hist.data_ptr(), (float*) scr_p.data_ptr(), (int) KA, (uint32_t) MASK, (int) nmax, bs);
        cudaError_t e = cudaPeekAtLastError();
        TORCH_CHECK(e == cudaSuccess, "psp: ", cudaGetErrorString(e));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("psp_encode", &psp_encode, "psp trellis quantizer"); }
