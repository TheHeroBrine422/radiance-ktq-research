#include "ops.h"
#include <chrono>
#include <cstdio>
int main(){ static u32 a[8192],b[8192],d[8192],z[8192]; for(int i=0;i<8192;i++) a[i]=i*2654435761u,b[i]=i*40503u^i;
 for(int o=0;o<O_N;o++){ auto t0=std::chrono::steady_clock::now(); Opd A{a,0,2},B{b,0,2},C{0,0x03010204,2}; for(int r=0;r<200;r++){ exec(o,d,A,B,C,z,0,8192); asm volatile(""::"m"(d)); } double us=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()*1e6/200; if(us>6) printf("%s %.1f  ",OI[o].n,us);} puts(""); }
