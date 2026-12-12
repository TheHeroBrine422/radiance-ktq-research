// spec355.h (w355) -- text form of a code (canonical, one line, no spaces), the value table builder and the rate patterns.
//   program:   v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f
//              ops: o=addc:A:C  o=flip:A:C  o=xsr:A  o=xsl:A  o=rot:A  o=addsl:A  o=remad:A:C  o=xors:A   (A decimal, C hex)
//              PERM terminal: t=perm;M=07070707;T=<Tlo hex8>.<Thi hex8>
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

static const char* OPNAME[OP_COUNT] = {"-", "addc", "flip", "xsr", "xsl", "rot", "addsl", "remad", "xors"};

static inline std::string prog_spec(const Prog& P) {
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
  if (P.term == TERM_BS) { snprintf(b, sizeof b, ";t=bs;M=%08x", P.M); s += b; }
  else { snprintf(b, sizeof b, ";t=perm;M=%08x;T=%08x.%08x", P.M, P.Tlo, P.Thi); s += b; }
  return s;
}

static inline std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> r; size_t p = 0;
  while (true) { size_t q = s.find(c, p); r.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p)); if (q == std::string::npos) break; p = q + 1; }
  return r;
}

static inline bool prog_parse(const std::string& spec, Prog& P) {
  P = Prog{}; int nop = 0; bool term = false;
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
    } else if (k == "t") { term = true; if (v == "bs") P.term = TERM_BS; else if (v == "perm") P.term = TERM_PERM; else return false; }
    else if (k == "M") P.M = (uint32_t)strtoul(v.c_str(), 0, 16);
    else if (k == "T") { std::vector<std::string> f = split(v, '.'); if (f.size() != 2) return false; P.Tlo = (uint32_t)strtoul(f[0].c_str(), 0, 16); P.Thi = (uint32_t)strtoul(f[1].c_str(), 0, 16); }
    else return false;
  }
  return term && nop == 3;
}

// A value table: q [V][2^L] (int16), qs = 1 / sd over all entries (population sd; the mean is not removed -- as w277's cbgen int8_table).
struct Table { int L = 16, V = 1; std::vector<int16_t> q; double qs = 1.0; std::string name; };

static inline void table_qs(Table& T) {
  double s = 0, s2 = 0; const size_t n = T.q.size();
  for (size_t i = 0; i < n; i++) s += T.q[i];
  const double mu = s / n;
  for (size_t i = 0; i < n; i++) { const double d = T.q[i] - mu; s2 += d * d; }
  T.qs = 1.0 / sqrt(s2 / n);
}

static inline void prog_table(const Prog& P, int L, Table& T) {
  T.L = L; T.V = P.V; const size_t S = (size_t)1 << L; T.q.assign(S * P.V, 0);
  int off[2] = {prog_off(P, 0), P.V == 2 ? prog_off(P, 1) : 0}; int q[2];
  for (size_t s = 0; s < S; s++) {
    prog_q(P, (uint32_t)s, off, q);
    T.q[s] = (int16_t)q[0]; if (P.V == 2) T.q[S + s] = (int16_t)q[1];
  }
  table_qs(T); T.name = prog_spec(P);
}

static inline bool load_tab(const std::string& path, int L, Table& T) {
  FILE* f = fopen(path.c_str(), "rb"); if (!f) return false;
  fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET);
  const bool i16 = path.size() > 4 && path.substr(path.size() - 4) == ".i16";
  const size_t S = (size_t)1 << L, ne = (size_t)n / (i16 ? 2 : 1);
  if (ne != S && ne != 2 * S) { fclose(f); fprintf(stderr, "%s: %ld bytes is not [V][2^%d]\n", path.c_str(), n, L); return false; }
  T.L = L; T.V = (int)(ne / S); T.q.resize(ne);
  if (i16) { if (fread(T.q.data(), 2, ne, f) != ne) { fclose(f); return false; } }
  else { std::vector<int8_t> b(ne); if (fread(b.data(), 1, ne, f) != ne) { fclose(f); return false; } for (size_t i = 0; i < ne; i++) T.q[i] = b[i]; }
  fclose(f);
  FILE* g = fopen((path + ".qs").c_str(), "r"); if (!g) return false;
  char buf[64] = {0}; if (!fgets(buf, sizeof buf, g)) { fclose(g); return false; } fclose(g);
  T.qs = atof(buf); T.name = "ref=tab:" + path;
  return true;
}

// A code from its spec (program or reference) at window L. false + message on a bad spec.
static inline bool code_table(const std::string& spec, int L, Table& T, Prog* Pout = nullptr) {
  if (spec.rfind("ref=tab:", 0) == 0) return load_tab(spec.substr(8), L, T);
  Prog P; if (!prog_parse(spec, P)) { fprintf(stderr, "bad spec: %s\n", spec.c_str()); return false; }
  if (!prog_valid(P, L)) { fprintf(stderr, "invalid program at L%d: %s\n", L, spec.c_str()); return false; }
  prog_table(P, L, T); if (Pout) *Pout = P; return true;
}

// Rate K = m / 16 -> bt's step pattern (bits a step; a step = V weights), period 16 steps, ktqi's even mask
// (common/ktqi_decode.h ktqi_mask: bit i set iff floor((i + 1) n / 16) - floor(i n / 16) = 1). V = 2: 2K bits a step.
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
