// bw346.hip (w346 item 2b/2c, dad1 / box2) -- the two bandwidths the placement model needs:
//   card:  a kernel streaming a large device buffer (16 B loads, grid-stride) -> read GB/s
//   H2D:   hipMemcpyAsync from pinned host memory
//   zero-copy: the same kernel reading host memory the device addresses in place (hipHostMalloc, mapped) -- what a routed GEMM does with a pool-only expert
//   scattered: the zero-copy read in expert-sized pieces (one workgroup run per piece, pieces picked at random out of a pool) for piece sizes 0.25 / 0.5 / 1 / 2 MB
// build: hipcc -O3 --offload-arch=gfx1201 bw346.hip -o bw346 ; run: ./bw346   (hold the card lock)
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)
__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = p[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) out[0] = a;
}
// pieces: block b reads piece idx[b % npieces] (piece_n uint4s) -- one run of the workgroup per piece
__global__ void rdp(const uint4* __restrict__ base, const unsigned* __restrict__ idx, size_t piece_n, unsigned* out) {
    const uint4* p = base + (size_t)idx[blockIdx.x] * piece_n; unsigned a = 0;
    for (size_t i = threadIdx.x; i < piece_n; i += blockDim.x) { uint4 v = p[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) out[0] = a;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0)); printf("device %s %s\n", pr.name, pr.gcnArchName);
    const size_t GB = 1ull << 30, N = 2 * GB; unsigned* out; CK(hipMalloc(&out, 4));
    void* d; CK(hipMalloc(&d, N)); CK(hipMemset(d, 1, N));
    auto timed = [&](auto f, int reps) { f(); CK(hipDeviceSynchronize()); double best = 1e30; for (int r = 0; r < reps; ++r) { double t = now(); f(); CK(hipDeviceSynchronize()); best = std::min(best, now() - t); } return best; };
    int grid = pr.multiProcessorCount * 16;
    double t = timed([&] { rd<<<grid, 256>>>((const uint4*)d, N / 16, out); }, 7); printf("card read       2 GiB: %7.1f GB/s\n", N / t / 1e9);
    void* h; CK(hipHostMalloc(&h, N, hipHostMallocMapped)); memset(h, 1, N);
    t = timed([&] { CK(hipMemcpyAsync(d, h, N, hipMemcpyHostToDevice, 0)); }, 5); printf("H2D pinned      2 GiB: %7.1f GB/s\n", N / t / 1e9);
    t = timed([&] { CK(hipMemcpyAsync(h, d, N, hipMemcpyDeviceToHost, 0)); }, 5); printf("D2H pinned      2 GiB: %7.1f GB/s\n", N / t / 1e9);
    void* hd; CK(hipHostGetDevicePointer(&hd, h, 0));
    t = timed([&] { rd<<<grid, 256>>>((const uint4*)hd, N / 16, out); }, 5); printf("zero-copy read  2 GiB: %7.1f GB/s  (kernel reads pinned host memory in place)\n", N / t / 1e9);
    std::mt19937 rng(346);
    for (size_t piece : {256ull << 10, 512ull << 10, 1ull << 20, 2ull << 20}) {
        size_t pn = piece / 16, npieces = N / piece, nb = 4096; std::vector<unsigned> idx(nb); for (auto& x : idx) x = rng() % npieces;
        unsigned* didx; CK(hipMalloc(&didx, nb * 4)); CK(hipMemcpy(didx, idx.data(), nb * 4, hipMemcpyHostToDevice));
        for (int zc = 0; zc < 2; ++zc) {
            const uint4* base = (const uint4*)(zc ? hd : d);
            t = timed([&] { rdp<<<(unsigned)nb, 256>>>(base, didx, pn, out); }, 5);
            printf("scattered %4zu KiB pieces, %s: %7.1f GB/s (%zu pieces)\n", piece >> 10, zc ? "host in place" : "card         ", nb * piece / t / 1e9, nb);
        }
        CK(hipFree(didx));
    }
    return 0;
}
