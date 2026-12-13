// spec355.h (w355) -- text form of a code (canonical, one line, no spaces), the value table builder and the rate patterns.
//   program:   v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f
//              ops: o=addc:A:C  o=flip:A:C  o=xsr:A  o=xsl:A  o=rot:A  o=addsl:A  o=remad:A:C  o=xors:A   (A decimal, C hex)
//              PERM terminal: t=perm;M=07070707;T=<Tlo hex8>.<Thi hex8>
//   w359: multi-word terminal: ;w=<W>:<madu|madt|madh|rot>:<a>[:<A1>/<B1>[:<A2>/<B2>..]] after the ops, masks M=<m0>.<m1>..
//              (perm: selectors); LUT terminal: t=lut;b=<lb>;sh=<lsh>[;F=<PATH>] (PATH: int8 [2^lb][V] q values, row-major)
//   reference: ref=tab:PATH   int8 (.i8) or int16 (.i16) table [V][2^L], value = q * qs with qs read from PATH.qs (w277's
//              cbgen / gf2 files: /data/work/w277/cb/{i8c_L16.i8, gf2_L16.i16, lc1_K2_L16.i8, ...}); V from the size.
#pragma once
#include "prog355.h"
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <algorithm>

static const char* OPNAME[OP_COUNT] = {"-", "addc", "flip", "xsr", "xsl", "rot", "addsl", "remad", "xors"};
static const char* WKNAME[WK_COUNT] = {"-", "madu", "madt", "madh", "rot"};

static inline std::string prog_spec(const Prog& P, const std::string& lutpath = "") {
  char b[256]; std::string s;
  snprintf(b, sizeof b, "v=%d;i=%d;A=%x;B=%x", P.V, P.I, P.A, P.B); s = b;
  for (int j = 0; j < 3; j++) {
    const P355Step o = P.op[j];
    switch (o.kind) {
      case OP_NONE: s += ";o=-"; break;
      case OP_ADDC: case OP_FLIP: case OP_REMAD: snprintf(b, sizeof b, ";o=%s:%d:%x", OPNAME[o.kind], o.a, o.c); s += b; break;
      default: snprintf(b, sizeof b, ";o=%s:%d", OPNAME[o.kind], o.a); s += b; break;
    }
  }
  const int nw = prog_nw(P);
  if (nw > 1) {
    snprintf(b, sizeof b, ";w=%d:%s:%d", nw, WKNAME[P.wk < WK_COUNT ? P.wk : 0], P.wa); s += b;
    if (P.wk != WK_ROT) for (int j = 1; j < nw; j++) { snprintf(b, sizeof b, ":%x/%x", P.wA[j - 1], P.wB[j - 1]); s += b; }
  }
  if (P.term == TERM_LUT) { snprintf(b, sizeof b, ";t=lut;b=%d;sh=%d", P.lb, P.lsh); s += b; if (!lutpath.empty()) s += ";F=" + lutpath; return s; }
  snprintf(b, sizeof b, ";t=%s;M=%08x", P.term == TERM_BS ? "bs" : "perm", P.M); s += b;
  for (int j = 1; j < nw; j++) { snprintf(b, sizeof b, ".%08x", P.Mw[j - 1]); s += b; }
  if (P.term == TERM_PERM) { snprintf(b, sizeof b, ";T=%08x.%08x", P.Tlo, P.Thi); s += b; }
  return s;
}

static inline std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> r; size_t p = 0;
  while (true) { size_t q = s.find(c, p); r.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p)); if (q == std::string::npos) break; p = q + 1; }
  return r;
}

static inline bool prog_parse(const std::string& spec, Prog& P, std::string* lutpath = nullptr) {
  P = Prog{}; int nop = 0; bool term = false; if (lutpath) lutpath->clear();
  for (const std::string& kv : split(spec, ';')) {
    size_t e = kv.find('='); if (e == std::string::npos) return false;
    const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
    if (k == "v") P.V = (uint8_t)atoi(v.c_str());
    else if (k == "i") P.I = (uint8_t)atoi(v.c_str());
    else if (k == "A") P.A = (uint32_t)strtoul(v.c_str(), 0, 16);
    else if (k == "B") P.B = (uint32_t)strtoul(v.c_str(), 0, 16);
    else if (k == "o") {
      if (nop >= 3) return false;
      std::vector<std::string> f = split(v, ':'); P355Step o = {OP_NONE, 0, 0}; int kind = -1;
      for (int i = 0; i < OP_COUNT; i++) if (f[0] == OPNAME[i]) kind = i;
      if (kind < 0) return false;
      o.kind = (uint8_t)kind;
      if (kind != OP_NONE) { if (f.size() < 2) return false; o.a = (uint8_t)atoi(f[1].c_str()); }
      if (kind == OP_ADDC || kind == OP_FLIP || kind == OP_REMAD) { if (f.size() < 3) return false; o.c = (uint32_t)strtoul(f[2].c_str(), 0, 16); }
      P.op[nop++] = o;
    } else if (k == "w") {
      std::vector<std::string> f = split(v, ':'); if (f.size() < 3) return false;
      P.W = (uint8_t)atoi(f[0].c_str()); int kind = -1;
      for (int i = 1; i < WK_COUNT; i++) if (f[1] == WKNAME[i]) kind = i;
      if (kind < 0 || P.W < 2 || P.W > 4) return false;
      P.wk = (uint8_t)kind; P.wa = (uint8_t)atoi(f[2].c_str());
      if (kind != WK_ROT) {
        if ((int)f.size() != 3 + P.W - 1) return false;
        for (int j = 1; j < P.W; j++) { std::vector<std::string> ab = split(f[2 + j], '/'); if (ab.size() != 2) return false; P.wA[j - 1] = (uint32_t)strtoul(ab[0].c_str(), 0, 16); P.wB[j - 1] = (uint32_t)strtoul(ab[1].c_str(), 0, 16); }
      } else if (f.size() != 3) return false;
    }
    else if (k == "t") { term = true; if (v == "bs") P.term = TERM_BS; else if (v == "perm") P.term = TERM_PERM; else if (v == "lut") P.term = TERM_LUT; else return false; }
    else if (k == "M") { std::vector<std::string> f = split(v, '.'); if (f.size() > 4) return false; P.M = (uint32_t)strtoul(f[0].c_str(), 0, 16); for (size_t j = 1; j < f.size(); j++) P.Mw[j - 1] = (uint32_t)strtoul(f[j].c_str(), 0, 16); if ((int)f.size() != prog_nw(P)) return false; }
    else if (k == "T") { std::vector<std::string> f = split(v, '.'); if (f.size() != 2) return false; P.Tlo = (uint32_t)strtoul(f[0].c_str(), 0, 16); P.Thi = (uint32_t)strtoul(f[1].c_str(), 0, 16); }
    else if (k == "b") P.lb = (uint8_t)atoi(v.c_str());
    else if (k == "sh") P.lsh = (uint8_t)atoi(v.c_str());
    else if (k == "F") { if (lutpath) *lutpath = v; }
    else return false;
  }
  return term && nop == 3;
}

// A value table: q [V][2^L] (int16), qs = 1 / sd over all entries (population sd; the mean is not removed -- as w277's cbgen int8_table).
struct Table { int L = 16, V = 1; std::vector<int16_t> q; double qs = 1.0; std::string name; };

// LUT terminal tables: int8 q values [2^lb][V] (file) <-> the q + 128 bytes prog_q reads.
static inline bool load_lut(const std::string& path, const Prog& P, std::vector<uint8_t>& lut) {
  const size_t n = (size_t)P.V << P.lb; lut.assign(n, 128);
  FILE* f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open LUT %s\n", path.c_str()); return false; }
  std::vector<int8_t> b(n); const size_t got = fread(b.data(), 1, n, f); char extra; const bool more = fread(&extra, 1, 1, f) == 1; fclose(f);
  if (got != n || more) { fprintf(stderr, "LUT %s: not %zu bytes ([2^%d][%d] int8)\n", path.c_str(), n, P.lb, P.V); return false; }
  for (size_t i = 0; i < n; i++) { if (b[i] < -127) return false; lut[i] = (uint8_t)(b[i] + 128); }
  return true;
}
// The stage-A stand-in table of a LUT program without F=: N(0,1) x 40 int8 entries from a fixed seed (the index map is what stage A scores).
static inline void lut_random(const Prog& P, std::vector<uint8_t>& lut, uint64_t seed = 359) {
  const size_t n = (size_t)P.V << P.lb; lut.resize(n);
  uint64_t z = seed * 0x9E3779B97F4A7C15ULL + n;
  auto nx = [&]() { z += 0x9E3779B97F4A7C15ULL; uint64_t y = z; y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ULL; y = (y ^ (y >> 27)) * 0x94D049BB133111EBULL; return y ^ (y >> 31); };
  for (size_t i = 0; i < n; i++) { const double u1 = ((nx() >> 11) + 1.0) / 9007199254740993.0, u2 = (nx() >> 11) / 9007199254740992.0;
    const double g = sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2); lut[i] = (uint8_t)(std::max(-127.0, std::min(127.0, round(40 * g))) + 128); }
}

static inline void table_qs(Table& T) {
  double s = 0, s2 = 0; const size_t n = T.q.size();
  for (size_t i = 0; i < n; i++) s += T.q[i];
  const double mu = s / n;
  for (size_t i = 0; i < n; i++) { const double d = T.q[i] - mu; s2 += d * d; }
  T.qs = 1.0 / sqrt(s2 / n);
}

static inline void prog_table(const Prog& P, int L, Table& T, const uint8_t* lut = nullptr) {
  T.L = L; T.V = P.V; const size_t S = (size_t)1 << L; T.q.assign(S * P.V, 0);
  int off[4]; for (int v = 0; v < 4; v++) off[v] = v < P.V ? prog_off(P, v) : 0;
  int q[4];
  for (size_t s = 0; s < S; s++) {
    prog_q(P, (uint32_t)s, off, q, lut);
    for (int v = 0; v < P.V; v++) T.q[(size_t)v * S + s] = (int16_t)q[v];
  }
  table_qs(T); T.name = prog_spec(P);
}

static inline bool load_tab(const std::string& path, int L, Table& T) {
  FILE* f = fopen(path.c_str(), "rb"); if (!f) return false;
  fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET);
  const bool i16 = path.size() > 4 && path.substr(path.size() - 4) == ".i16";
  const size_t S = (size_t)1 << L, ne = (size_t)n / (i16 ? 2 : 1);
  if (ne != S && ne != 2 * S && ne != 4 * S) { fclose(f); fprintf(stderr, "%s: %ld bytes is not [V][2^%d]\n", path.c_str(), n, L); return false; }
  T.L = L; T.V = (int)(ne / S); T.q.resize(ne);
  if (i16) { if (fread(T.q.data(), 2, ne, f) != ne) { fclose(f); return false; } }
  else { std::vector<int8_t> b(ne); if (fread(b.data(), 1, ne, f) != ne) { fclose(f); return false; } for (size_t i = 0; i < ne; i++) T.q[i] = b[i]; }
  fclose(f);
  FILE* g = fopen((path + ".qs").c_str(), "r"); if (!g) return false;
  char buf[64] = {0}; if (!fgets(buf, sizeof buf, g)) { fclose(g); return false; } fclose(g);
  T.qs = atof(buf); T.name = "ref=tab:" + path;
  return true;
}

// A code from its spec (program or reference) at window L. false + message on a bad spec. LUT programs read their table
// from F= (none: the fixed stage-A stand-in, lut_random).
static inline bool code_table(const std::string& spec, int L, Table& T, Prog* Pout = nullptr, std::vector<uint8_t>* lutout = nullptr) {
  if (spec.rfind("ref=tab:", 0) == 0) return load_tab(spec.substr(8), L, T);
  Prog P; std::string lp; if (!prog_parse(spec, P, &lp)) { fprintf(stderr, "bad spec: %s\n", spec.c_str()); return false; }
  if (!prog_valid(P, L)) { fprintf(stderr, "invalid program at L%d: %s\n", L, spec.c_str()); return false; }
  std::vector<uint8_t> lut;
  if (P.term == TERM_LUT) { if (!lp.empty()) { if (!load_lut(lp, P, lut)) return false; } else lut_random(P, lut); }
  prog_table(P, L, T, lut.empty() ? nullptr : lut.data()); T.name = spec; if (Pout) *Pout = P; if (lutout) *lutout = lut; return true;
}

// Rate K = m / 16 -> bt's step pattern (bits a step; a step = V weights), period 16 steps, ktqi's even mask
// (common/ktqi_decode.h ktqi_mask: bit i set iff floor((i + 1) n / 16) - floor(i n / 16) = 1). V = 2: 2K bits a step, V = 4: 4K.
static inline std::string rate_pattern(double K, int V) {
  const int m = (int)lround(K * 16 * V);
  const int KA = m / 16, n = m % 16;
  if (n == 0) return std::to_string(KA);
  int per = 16; for (int p : {2, 4, 8}) { bool ok = true; for (int i = 0; i < 16; i++) { const int a = ((i + 1) * n) / 16 - (i * n) / 16, b = (((i % p) + 1) * n) / 16 - ((i % p) * n) / 16; if (a != b) ok = false; } if (ok) { per = p; break; } }
  std::string s;
  for (int i = 0; i < per; i++) { const int d = KA + (((i + 1) * n) / 16 - (i * n) / 16); s += (i ? "," : "") + std::to_string(d); }
  return s;
}

// The scale grid centre a rate (unit-sd tables; mad L16's selected scale in w277: K2 1.01825, K2.5 1.03425, K3 1.05216,
// K4 1.12804; K1, K3.5, K5 interpolated / extrapolated -- only the centre of the search).
static inline double base_scale(double K) {
  static const double ks[] = {1, 2, 2.5, 3, 3.5, 4, 5}, sc[] = {0.88, 1.01825, 1.03425, 1.05216, 1.09, 1.12804, 1.15};
  if (K <= ks[0]) return sc[0];
  for (int i = 0; i < 6; i++) if (K <= ks[i + 1]) { const double t = (K - ks[i]) / (ks[i + 1] - ks[i]); return sc[i] + t * (sc[i + 1] - sc[i]); }
  return sc[6];
}
