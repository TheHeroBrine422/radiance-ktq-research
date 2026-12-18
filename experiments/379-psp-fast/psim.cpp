// SPDX-License-Identifier: Apache-2.0
// psim.cpp -- w390 (INDEX #379): host simulator of the 16 x 16 tile search under the tile's block metric (psp), to compare
// search algorithms on real LDLQ tiles before any kernel work. f32 costs (the card's psp kernel is fp16), same trellis,
// same two-pass tail-biting scheme (free pass rolled by 128 -> start node, then a pinned pass), same mad codebook.
//
//   g++ -O3 -march=native -fopenmp psim.cpp -o psim
//   psim PREFIX K [--tiles N] [--skip S] [--variants a,b,...]
//     PREFIX.x.f32 [T][256] tiles in ring order, PREFIX.vidx.i32 [T], PREFIX.V.f32 [blocks][256] (upper triangular,
//     visiting order; dumps of exl3v3_tool with LQ_PSPDUMPX / LQ_PSPDUMPV on the wip/w390 branch)
// Output: one JSON line a variant: the summed true loss sum_cols e^T D e, its ratio to plain and the share of exact psp's
// gain it keeps.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <omp.h>

static float LUT[65536];
static float f16r(float f) {   // round to fp16 and back (values well inside the normal range)
    union { float f; uint32_t u; } v; v.f = f;
    if (f == 0.0f) return f;
    uint32_t m = v.u & 0x7FFFFFu, rem = m & 0x1FFFu; m >>= 13;
    uint32_t e = (v.u >> 23) & 255u;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) { if (++m == 1024u) { m = 0; ++e; } }
    v.u = (v.u & 0x80000000u) | (e << 23) | (m << 13);
    return v.f;
}
static void lut_make() {
    // mad: index = byte sum of ((state A + B) & 0x3F3F3F3F), value = fp16((index - 126) 4 K_INV), K_INV = fp16 0x1EEE
    const float kinv = std::ldexp(1.0f + (float)(0x1EEE & 1023) / 1024.0f, ((0x1EEE >> 10) & 31) - 15);
    for (uint32_t s = 0; s < 65536; ++s) {
        const uint32_t h = (s * 0xD0474Bu + 0x2545F491u) & 0x3F3F3F3Fu;
        const int idx = (int)((h * 0x01010101u) >> 24);
        LUT[s] = f16r((float)(idx - 126) * 4.0f * kinv);
    }
}

struct Rate {
    int ka = 2; uint32_t mask = 0;
    int d(int i) const { return ka + (int)((mask >> (i & 15)) & 1u); }
    void make(double K) {
        const int m = (int)std::lround(K * 16);
        ka = m / 16; mask = 0;
        const int n = m % 16;
        for (int i = 0; i < 16; ++i) if (((i + 1) * n) / 16 - (i * n) / 16) mask |= 1u << i;
    }
};

// ring position -> group slot (which of the two interleaved columns) and visiting index in the column
static inline int pos_slot(int ri) { return (ri >> 2) & 1; }
static inline int pos_j(int ri) { return ((ri >> 3) & 3) * 4 + (ri & 3); }

static double true_loss(const float* x, const float* V, const uint16_t* st) {
    double s = 0;
    for (int cs = 0; cs < 16; ++cs) {
        double e[16];
        for (int i = 0; i < 16; ++i) {
            const int p = (cs >> 1) * 32 + (i >> 2) * 8 + (cs & 1) * 4 + (i & 3);
            e[i] = (double)x[p] - (double)LUT[st[p]];
        }
        for (int q = 0; q < 16; ++q) {
            double a = 0;
            for (int i = 0; i <= q; ++i) a += e[i] * (double)V[i * 16 + q];
            s += a * a;
        }
    }
    return s;
}
static double plain_loss(const float* x, const uint16_t* st) {
    double s = 0;
    for (int p = 0; p < 256; ++p) { const double e = (double)x[p] - (double)LUT[st[p]]; s += e * e; }
    return s;
}

struct Opt {
    bool psp = false;          // per-survivor pending sums under Vm (else plain squared error, weighted by Vm's diagonal when wdiag)
    bool wdiag = false;
    int  M = 0;                // > 0: reduced-state search, one survivor a bucket (node & (M - 1))
    int  shared = 0;           // 1: every survivor's target shift comes from the current best survivor's pending sums
    int  own = -1;             // class-shared: own pending contributions only from the last `own` steps, older ones from the best survivor (-1: off)
    const uint8_t* allow = nullptr;   // [256][65536] by ring position and out node: the corridor (pinned pass only)
    int  beam = 0;             // > 0: after every step only the `beam` cheapest survivors stay (M-algorithm on the search's own costs)
};

struct Work {
    std::vector<float> cost[2], pend[2];
    std::vector<uint32_t> node[2];
    std::vector<uint16_t> hst, hpr;     // [256][65536] chosen state, predecessor bucket
    std::vector<float> al, be;          // corridor: forward / backward plain costs [256][65536]
    std::vector<uint8_t> allow;
    std::vector<float> recent;          // own-recent mode: [2][65536][8] the last raw errors
    Work() {
        for (int a = 0; a < 2; ++a) { cost[a].resize(65536); pend[a].resize(65536 * 32); node[a].resize(65536); }
        hst.resize(256 * 65536); hpr.resize(256 * 65536);
    }
};

static const float INF = 1e30f;

// One pass over the ring from `roll`. pre_state < 0: free start (all in-nodes at 0), the end node is the cheapest and the
// return value is the in-node of ring position 0 on its path. pre_state >= 0: pinned start and end, states[] written.
static int pass(Work& w, const Rate& r, const float* x, const float* V, const float* Vm, int roll, int pre_state, const Opt& o,
                uint16_t* states, int nsteps = 256, int end_state = -2) {
    if (end_state == -2) end_state = pre_state;   /* a window: nsteps < 256 steps from `roll`, pinned at pre_state and end_state */
    int a = 0;
    const int w0 = 16 - r.d(roll);                         // width of the first position's in-nodes (= the last out-nodes)
    {
        const int nin = 1 << w0, nb = o.M > 0 ? std::min(nin, o.M) : nin;
        for (int b = 0; b < nb; ++b) { w.cost[a][b] = INF; w.node[a][b] = 0; }
        if (pre_state < 0) {
            for (int n = 0; n < nin; ++n) { const int b = n & (nb - 1); if (w.cost[a][b] == INF) { w.cost[a][b] = 0; w.node[a][b] = (uint32_t)n; } }
        } else { const int b = pre_state & (nb - 1); w.cost[a][b] = 0; w.node[a][b] = (uint32_t)pre_state; }
        if (o.psp) std::fill(w.pend[a].begin(), w.pend[a].begin() + (size_t)nb * 32, 0.0f);
    }
    int nb_in = o.M > 0 ? std::min(1 << w0, o.M) : (1 << w0);
    // bits still to come after step i (for the pinned end): rem[i] = sum of d(ri') over the later steps
    int rem[257]; rem[nsteps] = 0;
    for (int i = nsteps - 1; i >= 0; --i) rem[i] = rem[i + 1] + (i + 1 < nsteps ? r.d((i + 1 + roll) & 255) : 0);
    const int wE = 16 - r.d((roll + nsteps) & 255);       // width of the last step's out-nodes
    for (int i = 0; i < nsteps; ++i) {
        const int ri = (i + roll) & 255, Din = r.d(ri), Dout = r.d(ri + 1), Kr = 16 - Dout, Mn = 1 << Kr;
        const int nb_out = o.M > 0 ? std::min(Mn, o.M) : Mn;
        const int slot = pos_slot(ri), j = pos_j(ri), u = ri & 31;
        const float vjj = (o.psp || o.wdiag) ? Vm[j * 17] : 1.0f, xr = x[ri];
        float* cin = w.cost[a].data(); float* cout = w.cost[a ^ 1].data();
        uint32_t* nin_ = w.node[a].data(); uint32_t* nout = w.node[a ^ 1].data();
        uint16_t* hs = w.hst.data() + (size_t)i * 65536; uint16_t* hp = w.hpr.data() + (size_t)i * 65536;
        for (int b = 0; b < nb_out; ++b) cout[b] = INF;
        // pinned end: the out node's low (w0 - rem) bits must be the top bits of pre_state
        const int fixb = pre_state >= 0 ? std::max(0, wE - rem[i]) : 0;
        const uint32_t fixm = fixb > 0 ? ((1u << std::min(fixb, Kr)) - 1u) : 0u;
        const uint32_t fixv = fixb > 0 ? (((uint32_t)end_state >> rem[i]) & fixm) : 0u;
        const uint8_t* al = (o.allow && pre_state >= 0) ? o.allow + (size_t)ri * 65536 : nullptr;
        float refshift = 0.0f; bool useref = false;
        if (o.psp && o.shared && u != 0) {
            int best = 0; float bc = INF;
            for (int b = 0; b < nb_in; ++b) if (cin[b] < bc) { bc = cin[b]; best = b; }
            refshift = w.pend[a][(size_t)best * 32 + slot * 16 + j] / vjj; useref = true;
        }
        const float* pin = w.pend[a].data();
        for (int b = 0; b < nb_in; ++b) {
            const float c0 = cin[b];
            if (!(c0 < INF)) continue;
            const float xe = o.psp ? xr + (useref ? refshift : (u != 0 ? pin[(size_t)b * 32 + slot * 16 + j] / vjj : 0.0f)) : xr;
            const uint32_t base = nin_[b] << Din;
            for (uint32_t nbv = 0; nbv < (1u << Din); ++nbv) {
                const uint32_t s = base | nbv, on = s & (uint32_t)(Mn - 1);
                if (fixm && (on & fixm) != fixv) continue;
                if (al && !al[on]) continue;
                const float t = vjj * (xe - LUT[s]), cc = c0 + t * t;
                const uint32_t bo = on & (uint32_t)(nb_out - 1);
                if (cc < cout[bo]) { cout[bo] = cc; hs[bo] = (uint16_t)s; hp[bo] = (uint16_t)b; nout[bo] = on; }
            }
        }
        if (o.psp) {
            float* pout = w.pend[a ^ 1].data();
            const bool glast = u == 31;
            for (int bo = 0; bo < nb_out; ++bo) {
                if (!(cout[bo] < INF)) continue;
                float* po = pout + (size_t)bo * 32;
                if (glast) { std::memset(po, 0, 32 * sizeof(float)); continue; }
                if (u == 0) std::memset(po, 0, 32 * sizeof(float));
                else std::memcpy(po, pin + (size_t)hp[bo] * 32, 32 * sizeof(float));
                const float dd = xr - LUT[hs[bo]];
                for (int q = j + 1; q < 16; ++q) po[slot * 16 + q] += dd * V[j * 16 + q];   // the true metric's sums
            }
        }
        if (o.beam > 0 && o.beam < nb_out) {
            static thread_local std::vector<float> tmp;
            tmp.assign(cout, cout + nb_out);
            std::nth_element(tmp.begin(), tmp.begin() + o.beam, tmp.end());
            const float cut = tmp[(size_t)o.beam];
            for (int b = 0; b < nb_out; ++b) if (cout[b] > cut) cout[b] = INF;
        }
        a ^= 1; nb_in = nb_out;
    }
    int b;
    if (pre_state < 0) {
        b = 0; float bc = INF;
        for (int e = 0; e < nb_in; ++e) if (w.cost[a][e] < bc) { bc = w.cost[a][e]; b = e; }
    } else {
        b = end_state & (nb_in - 1);
        if (!(w.cost[a][b] < INF) || w.node[a][b] != (uint32_t)end_state) return -1;   // no path closes the ring
    }
    for (int i = nsteps - 1; i >= 0; --i) {
        const int ri = (i + roll) & 255;
        const uint16_t s = w.hst[(size_t)i * 65536 + b];
        if (states) states[ri] = s;
        else if (ri == 0) return (int)(s >> r.d(0));
        b = w.hpr[(size_t)i * 65536 + b];
    }
    return 0;
}

// The corridor: with the plain metric and the ring pinned at cs, the forward cost al[i][o] of out node o after ring
// position i and the backward cost be[i][o] from it to the end; allow = the M nodes a position with the lowest al + be.
static void corridor(Work& w, const Rate& r, const float* x, int cs, int M, const float* Vd /* weights or null */, double thr = -1,
                     double* cnt_sum = nullptr, int* cnt_max = nullptr, int cap = 0, int bshift = -1, bool alpha_only = false,
                     int hslots = 0, bool levels = false, int roll = 0, const float* xs = nullptr, int nsteps = 256, int cend = -2) {
    if (cend == -2) cend = cs;
    if (xs) x = xs;   /* the path-linearised metric: targets x + pend / V_jj of a tentative path, weights Vd's diagonal */
    if (w.al.empty()) { w.al.resize(256 * 65536); w.be.resize(256 * 65536); w.allow.resize(256 * 65536); }
    const int w0 = 16 - r.d(roll);
    std::vector<float> prev((size_t)1 << w0, INF);
    prev[(size_t)cs] = 0;
    for (int i = 0; i < nsteps; ++i) {
        const int ri = (i + roll) & 255;
        const int Din = r.d(ri), Dout = r.d(ri + 1), Mn = 1 << (16 - Dout), nin = 1 << (16 - Din);
        const float wt = Vd ? Vd[pos_j(ri) * 17] : 1.0f;
        float* al = w.al.data() + (size_t)i * 65536;
        for (int o = 0; o < Mn; ++o) al[o] = INF;
        const float* pv = i ? w.al.data() + (size_t)(i - 1) * 65536 : prev.data();
        for (int n = 0; n < nin; ++n) {
            if (!(pv[n] < INF)) continue;
            for (uint32_t nb = 0; nb < (1u << Din); ++nb) {
                const uint32_t s = ((uint32_t)n << Din) | nb, on = s & (uint32_t)(Mn - 1);
                const float t = wt * (x[ri] - LUT[s]), cc = levels ? f16r(pv[n] + t * t) : pv[n] + t * t;
                if (cc < al[on]) al[on] = cc;
            }
        }
    }
    {
        float* be = w.be.data() + (size_t)(nsteps - 1) * 65536;
        const int wE = 16 - r.d((roll + nsteps) & 255);
        for (int o = 0; o < (1 << wE); ++o) be[o] = o == cend ? 0.0f : INF;
    }
    for (int i = nsteps - 1; i >= 1; --i) {
        const int ri = (i + roll) & 255;
        const int Din = r.d(ri), Dout = r.d(ri + 1), Mn = 1 << (16 - Dout), nin = 1 << (16 - Din);
        const float wt = Vd ? Vd[pos_j(ri) * 17] : 1.0f;
        const float* be = w.be.data() + (size_t)i * 65536;
        float* bp = w.be.data() + (size_t)(i - 1) * 65536;
        for (int n = 0; n < nin; ++n) {
            float best = INF;
            for (uint32_t nb = 0; nb < (1u << Din); ++nb) {
                const uint32_t s = ((uint32_t)n << Din) | nb, on = s & (uint32_t)(Mn - 1);
                const float t = wt * (x[ri] - LUT[s]), cc = levels ? f16r(be[on] + t * t) : be[on] + t * t;
                if (cc < best) best = cc;
            }
            bp[n] = best;
        }
    }
    std::vector<float> th;
    for (int i = 0; i < nsteps; ++i) {
        const int ri = (i + roll) & 255;
        const int Mn = 1 << (16 - r.d(ri + 1));
        const float* al = w.al.data() + (size_t)i * 65536; const float* be = w.be.data() + (size_t)i * 65536;
        th.resize((size_t)Mn);
        for (int o = 0; o < Mn; ++o) th[(size_t)o] = al[o] + be[o];
        if (bshift >= 0) {   /* one member a bucket ((o >> bshift) & (M - 1)): its node with the lowest through-cost (or forward cost) */
            uint8_t* aw = w.allow.data() + (size_t)ri * 65536;
            const int nbk = std::min(M, Mn);
            std::vector<float> bc((size_t)nbk, INF); std::vector<int> bn((size_t)nbk, -1);
            int sh = bshift;
            while (sh > 0 && (Mn >> sh) < nbk) --sh;
            for (int o = 0; o < Mn; ++o) {
                const float t = alpha_only ? al[o] : al[o] + be[o];
                const int b = (o >> sh) & (nbk - 1);
                if (t < bc[(size_t)b]) { bc[(size_t)b] = t; bn[(size_t)b] = o; }
                aw[o] = 0;
            }
            for (int b = 0; b < nbk; ++b) if (bn[(size_t)b] >= 0) aw[bn[(size_t)b]] = 1;
            if (alpha_only && i == 255) { for (int o = 0; o < Mn; ++o) aw[o] = 0; aw[cs] = 1; }
            continue;
        }
        if (levels) {   /* the kernel's rule: level = floor((al + be - C*) / C* 1024) (fp16 costs), members = level <= L, L the largest with at most M */
            uint8_t* aw = w.allow.data() + (size_t)ri * 65536;
            const float cstar = w.al[(size_t)(nsteps - 1) * 65536 + cend], sc = 1024.0f / cstar;
            int hist[128] = {};
            for (int o = 0; o < Mn; ++o) {
                const float lv = (f16r(al[o] + be[o]) - cstar) * sc;
                const int L = lv < 0 ? 0 : (lv < 127.0f ? (int)lv : 127);
                aw[o] = (uint8_t)L;
                if (L < 127) hist[L]++;
            }
            int cum = 0, cutL = -1;
            for (int L = 0; L < 127; ++L) { if (cum + hist[L] > M && L > 0) break; cum += hist[L]; cutL = L; }
            int cnt = 0;
            for (int o = 0; o < Mn; ++o) { aw[o] = aw[o] <= cutL ? 1 : 0; cnt += aw[o]; }
            if (cnt_sum) *cnt_sum += cnt;
            if (cnt_max) *cnt_max = std::max(*cnt_max, cnt);
            continue;
        }
        if (hslots > 0) {   /* through-cost <= C* (1 + thr / 256), hashed into hslots slots, the lowest through-cost wins a slot */
            uint8_t* aw = w.allow.data() + (size_t)ri * 65536;
            const float cut = w.al[(size_t)(nsteps - 1) * 65536 + cend] * (float)(1.0 + thr / 256.0);
            std::vector<float> bc((size_t)hslots, INF); std::vector<int> bn((size_t)hslots, -1);
            int lg = 0; while ((1 << lg) < hslots) ++lg;
            int cnt = 0;
            for (int o = 0; o < Mn; ++o) {
                aw[o] = 0;
                const float t = al[o] + be[o];
                if (!(t <= cut)) continue;
                const int b = (int)((((uint32_t)o * 0x9E3779B1u) >> (32 - lg)));
                if (t < bc[(size_t)b]) { bc[(size_t)b] = t; bn[(size_t)b] = o; }
            }
            for (int b = 0; b < hslots; ++b) if (bn[(size_t)b] >= 0) { aw[bn[(size_t)b]] = 1; ++cnt; }
            if (cnt_sum) *cnt_sum += cnt;
            if (cnt_max) *cnt_max = std::max(*cnt_max, cnt);
            continue;
        }
        float cut = INF;
        if (thr >= 0) { const float cstar = w.al[(size_t)(nsteps - 1) * 65536 + cend]; cut = cstar * (float)(1.0 + thr / 256.0); }
        else if (M < Mn) { std::nth_element(th.begin(), th.begin() + M, th.end()); cut = th[(size_t)M]; }
        uint8_t* aw = w.allow.data() + (size_t)ri * 65536;
        int cnt = 0;
        for (int o = 0; o < Mn; ++o) {
            aw[o] = (al[o] + be[o]) <= cut ? 1 : 0;
            if (aw[o] && cap > 0 && cnt >= cap) aw[o] = 0;   /* the kernel's cap: members past the cap-th (node order) are dropped */
            cnt += aw[o];
        }
        if (cnt_sum) *cnt_sum += cnt;
        if (cnt_max) *cnt_max = std::max(*cnt_max, cnt);
    }
}

// D = V V^T -> the metric with the off-diagonal part of the correlation matrix cut to its `rank` largest |eigenvalue|
// directions, as an upper triangular Vr (Vr Vr^T = Dr). rank 0: the diagonal.
static void lowrank(const float* V, int rank, float* Vr) {
    double D[16][16], C[16][16], d[16];
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) { double s = 0; for (int q = 0; q < 16; ++q) s += (double)V[i * 16 + q] * V[j * 16 + q]; D[i][j] = s; }
    for (int i = 0; i < 16; ++i) d[i] = std::sqrt(D[i][i]);
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) C[i][j] = i == j ? 0.0 : D[i][j] / (d[i] * d[j]);
    double E[16][16] = {}, A[16][16];
    std::memcpy(A, C, sizeof A);
    for (int i = 0; i < 16; ++i) E[i][i] = 1;
    for (int sweep = 0; sweep < 60; ++sweep)
        for (int p = 0; p < 15; ++p) for (int q = p + 1; q < 16; ++q) {
            if (std::fabs(A[p][q]) < 1e-14) continue;
            const double th = 0.5 * std::atan2(2 * A[p][q], A[q][q] - A[p][p]), c = std::cos(th), s = std::sin(th);
            for (int k = 0; k < 16; ++k) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
            for (int k = 0; k < 16; ++k) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
            for (int k = 0; k < 16; ++k) { const double x = E[k][p], y = E[k][q]; E[k][p] = c * x - s * y; E[k][q] = s * x + c * y; }
        }
    int ord[16];
    for (int i = 0; i < 16; ++i) ord[i] = i;
    std::sort(ord, ord + 16, [&](int a, int b) { return std::fabs(A[a][a]) > std::fabs(A[b][b]); });
    double M[16][16];
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
        double s = i == j ? 1.0 : 0.0;
        for (int t = 0; t < rank; ++t) s += A[ord[t]][ord[t]] * E[i][ord[t]] * E[j][ord[t]];
        M[i][j] = s * d[i] * d[j];
    }
    double U[16][16] = {};
    for (int j = 15; j >= 0; --j) {
        double s = M[j][j];
        for (int q = j + 1; q < 16; ++q) s -= U[j][q] * U[j][q];
        U[j][j] = std::sqrt(std::max(s, 1e-12));
        for (int i = j - 1; i >= 0; --i) { double t = M[i][j]; for (int q = j + 1; q < 16; ++q) t -= U[i][q] * U[j][q]; U[i][j] = t / U[j][j]; }
    }
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Vr[i * 16 + j] = (float)U[i][j];
}

static std::vector<char> slurp(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "no %s\n", p.c_str()); std::exit(2); }
    std::fseek(f, 0, SEEK_END); const long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<char> b((size_t)n);
    if (std::fread(b.data(), 1, (size_t)n, f) != (size_t)n) std::exit(2);
    std::fclose(f);
    return b;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "psim PREFIX K [--tiles N] [--skip S] [--variants ...]\n"); return 2; }
    const std::string pre = argv[1];
    Rate r; r.make(std::atof(argv[2]));
    int64_t want = 512, skip = 1; std::string vs = "psp,psp_p0plain,wdiag,shared,red4096,red1024,cor4096,cor1024,cor256,rank1,rank2,rank4";
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--tiles")) want = std::atoll(argv[i + 1]);
        if (!std::strcmp(argv[i], "--skip")) skip = std::atoll(argv[i + 1]);
        if (!std::strcmp(argv[i], "--variants")) vs = argv[i + 1];
    }
    lut_make();
    std::vector<char> xb, ib, vb;
    if (pre.rfind("synth", 0) == 0) {   /* synthA: N(0,1) tiles, a random upper-triangular V a tile (diag 1 + 0.5 u, off-diagonal A n), mean V_jj^2 = 1 */
        const double A = std::atof(pre.c_str() + 5);
        const int64_t n = want * skip;
        xb.resize((size_t)n * 256 * 4); ib.resize((size_t)n * 4); vb.resize((size_t)n * 256 * 4);
        uint64_t sd = 0x9E3779B97F4A7C15ull;
        auto u01 = [&]() { sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17; return (double)(sd >> 11) / 9007199254740992.0; };
        auto nrm = [&]() { return std::sqrt(-2.0 * std::log(u01() + 1e-300)) * std::cos(6.283185307179586 * u01()); };
        float* X_ = (float*)xb.data(); int32_t* I_ = (int32_t*)ib.data(); float* V_ = (float*)vb.data();
        for (int64_t t = 0; t < n; ++t) {
            I_[t] = (int32_t)t;
            for (int i = 0; i < 256; ++i) X_[t * 256 + i] = (float)nrm();
            double ms = 0;
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
                const double v = j < i ? 0.0 : (j == i ? 1.0 + 0.5 * u01() : A * nrm());
                V_[t * 256 + i * 16 + j] = (float)v;
                if (i == j) ms += v * v;
            }
            const float sc = (float)(1.0 / std::sqrt(ms / 16.0));
            for (int i = 0; i < 256; ++i) V_[t * 256 + i] *= sc;
        }
    } else { xb = slurp(pre + ".x.f32"); ib = slurp(pre + ".vidx.i32"); vb = slurp(pre + ".V.f32"); }
    const float* X = (const float*)xb.data(); const int32_t* VI = (const int32_t*)ib.data(); const float* VV = (const float*)vb.data();
    const int64_t Tall = (int64_t)ib.size() / 4;
    std::vector<int64_t> pick;
    for (int64_t t = 0; t < Tall && (int64_t)pick.size() < want; t += skip) pick.push_back(t);
    const int64_t T = (int64_t)pick.size();
    std::vector<std::string> names;
    for (size_t p = 0; p <= vs.size();) { const size_t q = vs.find(',', p); names.push_back(vs.substr(p, q == std::string::npos ? q : q - p)); if (q == std::string::npos) break; p = q + 1; }
    names.insert(names.begin(), "plain");
    const int NV = (int)names.size();
    std::vector<double> loss((size_t)NV * T, 0.0), ploss((size_t)NV * T, 0.0);
    std::vector<int> fail((size_t)NV, 0), cmax((size_t)NV, 0);
    std::vector<double> csum((size_t)NV, 0.0);
    #pragma omp parallel
    {
        Work w;
        std::vector<float> Vr(256), Vd(256);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t ti = 0; ti < T; ++ti) {
            const float* x = X + pick[(size_t)ti] * 256; const float* V = VV + (int64_t)VI[pick[(size_t)ti]] * 256;
            uint16_t st[256];
            Opt plain;
            const int cs_plain = pass(w, r, x, V, V, 128, -1, plain, nullptr);
            for (int v = 0; v < NV; ++v) {
                const std::string& nm = names[(size_t)v];
                Opt o; int cs = cs_plain; const float* Vm = V; int rc = 0;
                if (nm == "plain") { }
                else if (nm == "psp") { o.psp = true; cs = pass(w, r, x, V, V, 128, -1, o, nullptr); }
                else if (nm == "psp_p0plain" || nm == "psp_p0plain_r") { o.psp = true; }
                else if (nm.rfind("levr", 0) == 0 || nm.rfind("levx", 0) == 0 || nm.rfind("levt", 0) == 0 || nm.rfind("levw", 0) == 0) {   /* levrM: lev corridor + the rolled refinement pass */
                    o.psp = true;
                    corridor(w, r, x, cs, std::atoi(nm.c_str() + 4), nullptr, -1, nullptr, nullptr, 0, -1, false, 0, true);
                    o.allow = w.allow.data();
                }
                else if (nm == "wdiag") { o.wdiag = true; for (int i = 0; i < 256; ++i) Vd[(size_t)i] = 0; for (int i = 0; i < 16; ++i) { double s = 0; for (int q = 0; q < 16; ++q) s += (double)V[i * 16 + q] * V[i * 16 + q]; Vd[(size_t)i * 17] = (float)std::sqrt(s); } Vm = Vd.data(); }
                else if (nm == "shared") { o.psp = true; o.shared = 1; }
                else if (nm.rfind("red", 0) == 0) { o.psp = true; o.M = std::atoi(nm.c_str() + 3); }
                else if (nm.rfind("pred", 0) == 0) { o.M = std::atoi(nm.c_str() + 4); }
                else if (nm.rfind("bkt", 0) == 0 || nm.rfind("abk", 0) == 0) {   /* bktM_S / abkM_S: best through-cost (forward cost) node a bucket */
                    o.psp = true;
                    const size_t u = nm.find('_');
                    corridor(w, r, x, cs, std::atoi(nm.c_str() + 3), nullptr, -1, nullptr, nullptr, 0, std::atoi(nm.c_str() + u + 1), nm[0] == 'a');
                    o.allow = w.allow.data();
                }
                else if (nm.rfind("lev", 0) == 0) {   /* levM: the kernel's level-histogram top-M corridor on fp16 costs */
                    o.psp = true;
                    double cs_ = 0; int cm = 0;
                    corridor(w, r, x, cs, std::atoi(nm.c_str() + 3), nullptr, -1, &cs_, &cm, 0, -1, false, 0, true);
                    o.allow = w.allow.data();
                    #pragma omp critical
                    { csum[(size_t)v] += cs_ / 256.0; cmax[(size_t)v] = std::max(cmax[(size_t)v], cm); }
                }
                else if (nm.rfind("hthr", 0) == 0) {   /* hthrD_M */
                    o.psp = true;
                    const size_t u = nm.find('_');
                    double cs_ = 0; int cm = 0;
                    corridor(w, r, x, cs, 0, nullptr, std::atof(nm.c_str() + 4), &cs_, &cm, 0, -1, false, std::atoi(nm.c_str() + u + 1));
                    o.allow = w.allow.data();
                    #pragma omp critical
                    { csum[(size_t)v] += cs_ / 256.0; cmax[(size_t)v] = std::max(cmax[(size_t)v], cm); }
                }
                else if (nm.rfind("beam", 0) == 0) { o.psp = true; o.beam = std::atoi(nm.c_str() + 4); }
                else if (nm.rfind("thr", 0) == 0) {   /* thrD or thrDcCAP: through-cost <= C* (1 + D / 256), at most CAP members a position */
                    o.psp = true;
                    const size_t cpos = nm.find('c');
                    double cs_ = 0; int cm = 0;
                    corridor(w, r, x, cs, 0, nullptr, std::atof(nm.c_str() + 3), &cs_, &cm, cpos == std::string::npos ? 0 : std::atoi(nm.c_str() + cpos + 1));
                    o.allow = w.allow.data();
                    #pragma omp critical
                    { csum[(size_t)v] += cs_ / 256.0; cmax[(size_t)v] = std::max(cmax[(size_t)v], cm); }
                }
                else if (nm.rfind("cor", 0) == 0) { o.psp = true; corridor(w, r, x, cs, std::atoi(nm.c_str() + 3), nullptr); o.allow = w.allow.data(); }
                else if (nm.rfind("rank", 0) == 0) { o.psp = true; lowrank(V, std::atoi(nm.c_str() + 4), Vr.data()); Vm = Vr.data(); }
                else { std::fprintf(stderr, "variant %s?\n", nm.c_str()); std::exit(2); }
                // rank-r variants search under Vr: the pending sums must be Vr's (pass() updates them with its V argument)
                bool refine = false;
                rc = pass(w, r, x, Vm, Vm, 0, cs, o, st);
                if (rc >= 0 && (nm == "psp_p0plain_r" || nm.rfind("levr", 0) == 0 || nm.rfind("levx", 0) == 0 || nm.rfind("levt", 0) == 0)) refine = true;
                if (rc >= 0 && nm.rfind("levw", 0) == 0) {
                    const int M_ = std::atoi(nm.c_str() + 4), W = std::atoi(nm.c_str() + nm.find('_') + 1);
                    const int a0 = (256 - W / 2) & 255, b0 = W / 2;
                    const int cA = (int)(st[a0] >> r.d(a0)), cB = (int)(st[b0] >> r.d(b0));
                    corridor(w, r, x, cA, M_, nullptr, -1, nullptr, nullptr, 0, -1, false, 0, true, a0, nullptr, W, cB);
                    o.allow = w.allow.data();
                    uint16_t st2[256];
                    std::memcpy(st2, st, sizeof st2);
                    if (pass(w, r, x, Vm, Vm, a0, cA, o, st2, W, cB) >= 0 && true_loss(x, V, st2) <= true_loss(x, V, st)) std::memcpy(st, st2, sizeof st);
                }
                const int nref = nm.rfind("levt", 0) == 0 ? 2 : 1;   /* levt: three rounds (roll 0, 128, 0) */
                for (int rf = 0; refine && rf < nref; ++rf) {   /* the seam freed: pinned at the in-node of position 128 (0) on the path so far, rolled */
                    const int rl = rf == 0 ? 128 : 0;
                    const int c2 = (int)(st[rl] >> r.d(rl));
                    if (o.allow) {
                        float xs[256];
                        const bool lin = nm.rfind("levx", 0) == 0;
                        if (lin) {   /* targets shifted by the current path's pending sums */
                            for (int cs_ = 0; cs_ < 16; ++cs_) {
                                float e[16];
                                for (int i = 0; i < 16; ++i) { const int p = (cs_ >> 1) * 32 + (i >> 2) * 8 + (cs_ & 1) * 4 + (i & 3); e[i] = x[p] - LUT[st[p]]; }
                                for (int q = 0; q < 16; ++q) {
                                    float a = 0; for (int i = 0; i < q; ++i) a += e[i] * V[i * 16 + q];
                                    const int p = (cs_ >> 1) * 32 + (q >> 2) * 8 + (cs_ & 1) * 4 + (q & 3);
                                    xs[p] = x[p] + a / V[q * 17];
                                }
                            }
                        }
                        corridor(w, r, x, c2, std::atoi(nm.c_str() + 4), lin ? V : nullptr, -1, nullptr, nullptr, 0, -1, false, 0, true, rl, lin ? xs : nullptr);
                        o.allow = w.allow.data();
                    }
                    uint16_t st2[256];
                    if (pass(w, r, x, Vm, Vm, rl, c2, o, st2) >= 0 && true_loss(x, V, st2) <= true_loss(x, V, st)) std::memcpy(st, st2, sizeof st);
                }
                if (rc < 0) {   /* no closing path (reduced-state variants): the plain result */
                    Opt p2;
                    pass(w, r, x, V, V, 0, cs_plain, p2, st);
                    #pragma omp atomic
                    fail[(size_t)v]++;
                }
                loss[(size_t)v * T + ti] = true_loss(x, V, st);
                ploss[(size_t)v * T + ti] = plain_loss(x, st);
            }
        }
    }
    auto tot = [&](const std::vector<double>& a, int v) { double s = 0; for (int64_t t = 0; t < T; ++t) s += a[(size_t)v * T + t]; return s; };
    int ipsp = -1;
    for (int v = 0; v < NV; ++v) if (names[(size_t)v] == "psp") ipsp = v;
    const double lp = tot(loss, 0), lx = ipsp >= 0 ? tot(loss, ipsp) : 0;
    for (int v = 0; v < NV; ++v) {
        const double l = tot(loss, v);
        std::printf("{\"prefix\":\"%s\",\"K\":%s,\"tiles\":%lld,\"variant\":\"%s\",\"loss\":%.6e,\"over_plain\":%.5f,\"gain_share\":%.4f,\"sse_over_plain\":%.5f,\"fallbacks\":%d,\"members_mean\":%.0f,\"members_max\":%d}\n",
                    pre.c_str(), argv[2], (long long)T, names[(size_t)v].c_str(), l, l / lp, ipsp >= 0 ? (lp - l) / (lp - lx) : 0.0,
                    tot(ploss, v) / tot(ploss, 0), fail[(size_t)v], csum[(size_t)v] / (double)T, cmax[(size_t)v]);
    }
    return 0;
}
