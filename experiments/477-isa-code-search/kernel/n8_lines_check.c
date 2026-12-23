/* n8_lines_check: every line of n8_codes.tsv (stdin) over all 2^20 windows, independent of n8_lines.py: test vectors, range, int8 value from w494's packing (q8), bias24 against 126 x sum(x). cc -O2 -o c n8_lines_check.c && ./c < n8_codes.tsv */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t sum(uint32_t u, uint32_t c, uint32_t a, uint32_t b, uint32_t m) {
    uint32_t t = 0, h; int j;
    for (j = 0; j < 8; ++j) t += (u >> 4 * j & 15) * (c >> 4 * j & 15);
    h = ((t & 0xFFFFFFu) * a + b) & m;
    return (h & 255u) + (h >> 8 & 255u) + (h >> 16 & 255u) + (h >> 24);
}
int main(void) {
    char l[1024]; int bad = 0, n = 0;
    while (fgets(l, sizeof l, stdin)) {
        char K[8]; unsigned c, a, b, m, u; int bias, lo, hi, q8, x, e = 0, mn = 9999, mx = -9999; float r; char *v;
        if (sscanf(l, "%7s n8 c=%x sg=uu d=000000 a=%x b=%x mask=%x bias=%d step=1eee %d %d %d %f", K, &c, &a, &b, &m, &bias, &lo, &hi, &q8, &r) != 10) continue;
        m *= 0x01010101u; ++n;
        for (v = strrchr(l, '\t'); v && *v;) { unsigned s; int k; if (sscanf(v, " %x:%u%n", &u, &s, &k) != 2) break; e += sum(u, c, a, b, m) != s; v += k; }
        for (u = 0; u < 1u << 20; ++u) { int d = (int)sum(u, c, a, b, m) - bias, q = (d + 1) >> 2; e += (int8_t)(uint8_t)(((uint32_t)(d + bias + q8) & 1023u) >> 2) != q; if (m != 0xFFFFFFFFu) e += q * 4 != d; if (d < mn) mn = d; if (d > mx) mx = d; }
        { uint32_t f = ((uint32_t)bias / 2 * 0x0EFBEFBFu) & 0xFFFFFFu; for (x = -8128; x <= 8128; ++x) e += (int)(((uint32_t)(126 * x) & 0xFFFFFFu) * f << 8) >> 8 != bias * x; }
        e += mn != lo || mx != hi || mn < -513 || mx > 510; printf("K %s: %d..%d, %d errors\n", K, mn, mx, e); bad += e != 0;
    }
    printf("%d lines, %d bad\n", n, bad); return bad || !n;
}
