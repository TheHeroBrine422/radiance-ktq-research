#include <stdint.h>
#include <stdio.h>
/* c: a 4-bit weight a nibble of u; su / sw: the nibbles of u / of c are two's complement; d: v_dot8's own addend */
static uint32_t n8_sum(uint32_t u, uint32_t c, int su, int sw, uint32_t d, uint32_t a, uint32_t b) {
    uint32_t t = d, h; int j;
    for (j = 0; j < 8; ++j) { int x = u >> 4 * j & 15, w = c >> 4 * j & 15; if (su && x > 7) x -= 16; if (sw && w > 7) w -= 16; t += (uint32_t)(x * w); }
    h = (t & 0xFFFFFFu) * a + b;                                  /* v_mad_u32_u24 */
    return (h & 255u) + (h >> 8 & 255u) + (h >> 16 & 255u) + (h >> 24);   /* S4 */
}
/* value = (S4 - bias) * step, step = fp16 0x1eee; int8 value q = (S4 - bias + 1) >> 2, arithmetic shift */

int main(void){ struct {uint32_t c,a,b;int bias;} L[2]={{0x2ec5c,0x4a138a,0x540e298b,564},{0xc2fe1,0x497fa0,0xea9b3857,464}}; uint32_t v[6]={0,1,0x12345,0xabcde,0x80000,0xfffff}; int i,j;
for(i=0;i<2;i++){ int lo=9999,hi=-9999,ql=999,qh=-999; uint32_t u; for(j=0;j<6;j++) printf("%05x:%u ",v[j],n8_sum(v[j],L[i].c,0,0,0,L[i].a,L[i].b));
 for(u=0;u<1u<<20;u++){ int d=(int)n8_sum(u,L[i].c,0,0,0,L[i].a,L[i].b)-L[i].bias,q=(d+1)>>2; uint32_t f=((uint32_t)(d+L[i].bias)+1025u-(uint32_t)L[i].bias)&1023u; int k=(int8_t)(uint8_t)(f>>2); if(k!=q){printf("PACK8 differs\n");return 1;} if(d<lo)lo=d; if(d>hi)hi=d; if(q<ql)ql=q; if(q>qh)qh=q; }
 { uint32_t f=((uint32_t)L[i].bias/2*0x0EFBEFBFu)&0xFFFFFFu; int x,ok=1; for(x=-8128;x<=8128;x++){ uint32_t r=((uint32_t)(126*x)&0xFFFFFFu)*f; int y=(int)(r<<8)>>8; ok&=y==L[i].bias*x; } printf("| S4-bias %d..%d q %d..%d bias24 %s\n",lo,hi,ql,qh,ok?"ok":"BAD"); } } return 0; }