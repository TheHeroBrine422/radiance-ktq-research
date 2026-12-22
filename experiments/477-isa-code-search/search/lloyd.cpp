// lloyd.cpp (w490): what a free value table can reach at L16. Start from a table (float32 [65536], or gf2 / strat made by python), then repeat: encode fresh Gaussian tiles
// with the exact two-pass search, set every state's value to the mean of the samples that used it (shrunk to its old value by tau counts), measure on other tiles.
//   lloyd K IN.f32 OUT.f32 ITERS TILES THREADS [TEST=2048] [tau=20] [first test tile] -> K_eff of the start and of each iteration against mad on the same tiles
#include "lab484.cpp"
#include <thread>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>
#include <cstdio>
using std::vector; typedef int16_t i16;
static std::string PAT; 
static void enc(const Cfg &C0, Work &W, const float *xo, double f, u32 *st) { Cfg C = C0; const int T = 256, L = C.L; const size_t S = (size_t)1 << L, Mmax = (size_t)1 << (L - C.kmin); (void)S; u32 cc = 0;
  for (int ps = 0; ps < 2; ps++) { float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data(); const size_t Mp = (size_t)1 << (L - C.k(0)); const int roll = ps == 0 ? T / 2 : 0; if (ps == 0) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[cc] = 0; }
    for (int t = 0; t < T; t++) { exact_step_dispatch(C, C.k(t), cur, nw, bp + (size_t)t * Mmax, C.Wn(t), (float)(xo[(t + roll) % T] / f), 0.f); std::swap(cur, nw); }
    const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = cc; if (ps == 0) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; } size_t m = me; const int stop = ps == 0 ? T / 2 : 0;
    for (int t = T - 1; t >= stop; t--) { const u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m; if (ps == 1) st[t] = s; m = s >> C.k(t); } if (ps == 0) cc = (u32)m; } }
int main(int ac, char **av) { const double K = atof(av[1]); const int IT = atoi(av[4]); const int NTi = atoi(av[5]), NT = atoi(av[6]), TE = ac > 7 ? atoi(av[7]) : 2048; const double tau = ac > 8 ? atof(av[8]) : 20; const long t0 = ac > 9 ? atol(av[9]) : 0; const int k = (int)K; PAT = K == k ? std::to_string(k) : std::to_string(k) + "," + std::to_string(k + 1);
  vector<float> v(65536); FILE *f = fopen(av[2], "rb"); if (!f || fread(v.data(), 4, 65536, f) != 65536) return 1; fclose(f); vector<float> md(65536); for (u32 u = 0; u < 65536; u++) { const u32 h = (u * 0xD0474Bu + 0x2545F491u) & 0x3F3F3F3F; md[u] = (float)(int)(h * 0x01010101u >> 24) - 126; }
  auto norm = [](vector<float> &t) { double s = 0, q = 0; for (float x : t) s += x; s /= 65536; for (float x : t) q += (x - s) * (x - s); q = sqrt(q / 65536); for (float &x : t) x = (float)((x - s) / q); }; norm(v); norm(md);
  // run nt tiles; if acc: per-state sums. returns per-tile D. values v are on the reconstruction scale already
  auto run = [&](const vector<float> &val, long seed, long first, int nt, vector<double> *sum, vector<double> *cnt) { vector<i16> q(65536); float mx = 0; for (float x : val) mx = std::max(mx, fabsf(x)); const double qs = mx / 30000; for (int i = 0; i < 65536; i++) q[i] = (i16)lrint(val[i] / qs); vector<double> D(nt); std::atomic<int> n{0}; std::mutex mu; vector<std::thread> T;
    for (int t = 0; t < NT; t++) T.emplace_back([&]() { Cfg C; C.L = 16; C.V = 1; C.N = 256; C.T = 256; setpat(C, PAT.c_str()); C.S = 65536; C.qs = (float)qs; C.cb = q.data(); Work W; W.init(C); vector<double> s(sum ? 65536 : 0), c(sum ? 65536 : 0); int i; u32 st[256]; float x[256]; while ((i = n++) < nt) { u64 rs = (u64)seed * 1000003ULL + (u64)(first + i) * 7919ULL + 17; for (auto &z : x) z = (float)gauss(&rs); enc(C, W, x, qs, st); double d = 0; for (int t2 = 0; t2 < 256; t2++) { const double e = x[t2] - qs * q[st[t2]]; d += e * e; if (sum) s[st[t2]] += x[t2], c[st[t2]] += 1; } D[i] = d / 256; } if (sum) { std::lock_guard<std::mutex> l(mu); for (int j = 0; j < 65536; j++) (*sum)[j] += s[j], (*cnt)[j] += c[j]; } }); for (auto &t : T) t.join(); return D; };
  auto best = [&](const vector<float> &val, double c0) { double c = c0, h = .03; for (int it = 0; it < 4; it++) { double e[3]; for (int j = 0; j < 3; j++) { vector<float> w(val); for (float &x : w) x = (float)(x * c * (1 + (j - 1) * h)); auto D = run(w, 4242, 0, 96, 0, 0); e[j] = 0; for (double d : D) e[j] += d; } const double den = e[0] - 2 * e[1] + e[2]; double st = den > 0 ? .5 * (e[0] - e[2]) / den : (e[0] < e[2] ? -1 : 1); st = std::clamp(st, -1.5, 1.5); c *= 1 + st * h; if (fabs(st) < .7) h *= .7; } return c; };
  auto scale = [&](vector<float> &t, double c) { for (float &x : t) x = (float)(x * c); }; scale(md, best(md, 1.05)); scale(v, best(v, 1.05)); const auto B = run(md, 777, t0, TE, 0, 0); double mb = 0; for (double d : B) mb += d; mb /= TE; printf("K %g mad %.5f (%d test tiles)\n", K, -log(mb) / log(4.), TE);
  for (int it = 0; it <= IT; it++) { auto D = run(v, 777, t0, TE, 0, 0); double m = 0, s = 0; for (double d : D) m += d; m /= TE; for (int i = 0; i < TE; i++) { const double r = D[i] / m - B[i] / mb; s += r * r; } printf("iter %d gain %+.5f se %.5f\n", it, -log(m / mb) / log(4.), sqrt(s) / TE / log(4.)); fflush(stdout); if (it == IT) break;
    vector<double> su(65536, 0), c(65536, 0); run(v, 9000 + it, 0, NTi, &su, &c); double mv = 0, ch = 0; for (int i = 0; i < 65536; i++) { const float o = v[i]; v[i] = (float)((su[i] + tau * o) / (c[i] + tau)); ch += (v[i] - o) * (v[i] - o); mv += c[i] == 0; } printf("  rms change %.4f, unused states %.0f\n", sqrt(ch / 65536), mv); }
  f = fopen(av[3], "wb"); fwrite(v.data(), 4, 65536, f); fclose(f); }
