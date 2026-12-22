#include "core.h"
#include "lab484.cpp"
#include "gx_host.h"
int main(){ const int L=16,ring=8; for(double K:{2.,2.5}){ const char*pat=K==2?"2":"2,3"; vector<float> v; gx_table("2,0,0,0,15,8,4,0/64,1,0,0,0,0,2,2,2,0,d0f11bc,86b40004/28,0,3,0,0,0,2,2,2,363525,0,5847d756",L,v); double s=0,s2=0; for(float y:v)s+=y; s/=v.size(); for(float y:v)s2+=(y-s)*(y-s); s2=sqrt(s2/v.size()); vector<int16_t> cb(v.size()); for(size_t i=0;i<v.size();i++)cb[i]=(int16_t)lrint((v[i]-s)/s2*2048);
 auto mk=[&](int N){Cfg C; C.L=L;C.V=1;C.N=C.T=N;setpat(C,pat);C.S=1<<L;C.qs=1/2048.f;C.cb=cb.data();return C;}; const double f=gx_scale(K)/2048; const int N=2048; Cfg A=mk(N),B=mk(256); Work WA,WB; WA.init(A); WB.init(B); vector<float> x; gx_tiles(1490,0,256,x);
 double tot=0, tw[4]={0}; int dif[4]={0}; for(int r=0;r<32;r++){ const float*o=x.data()+r*N; vector<float> xs(N),xr(N); for(int i=0;i<N;i++) xs[i]=o[i]/f, xr[i]=o[(i+N/2)%N]/f; u32 ca=0; pass(A,WA,xr.data(),true,0,nullptr,&ca,nullptr); bool ok; tot+=pass(A,WA,xs.data(),false,ca,nullptr,nullptr,&ok);
  for(int q=0;q<4;q++){ const int w=64<<q; Cfg B=mk(2*w); Work WB; WB.init(B); vector<float> xb(2*w); for(int i=0;i<2*w;i++) xb[i]=o[(i+N-w)%N]/f; u32 c=0; pass(B,WB,xb.data(),true,0,nullptr,&c,nullptr); dif[q]+=c!=ca; tw[q]+=pass(A,WA,xs.data(),false,c,nullptr,nullptr,&ok);} }
 for(int q=0;q<4;q++) printf("K%g window %d: other start in %d of 32 rings, error x%.5f of the full-ring warm-up\n",K,64<<q,dif[q],tw[q]/tot);} }
void gx_table(const string &ser, int L, vector<float> &v) { LB = L; static States S; static Buf b; const u32 n = 1u << L; static bool h=false; if(!h){ vector<u32> a(n); for (u32 i = 0; i < n; i++) a[i] = i; S.set(a); b.init(n); h=true;} Prog p; des(ser.c_str(), p); values(p, S, b, n); v.assign(b.v.begin(), b.v.begin() + n); }
void gx_tiles(uint64_t seed, long first, int nt, vector<float> &x) { x.resize((size_t)nt * 256); for (int i = 0; i < nt; i++) { u64 rs = seed * 1000003ULL + (u64)(first + i) * 7919ULL + 17; for (int t = 0; t < 256; t++) x[(size_t)i * 256 + t] = (float)gauss(&rs); } }
double gx_scale(double K) { return scof(K); }
