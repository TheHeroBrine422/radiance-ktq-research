# w355 code search report

## Stage A coverage

1,651,206 candidates over 908 structures (cap 4 extra VALU). Discrete grid = shifts / bits / masks / selectors / table styles (mixed radix, swept exhaustively when it is no larger than n_A); multipliers, addends and PERM tables are drawn at random (2^24-2^56 values a structure: covered only by sampling -- mad is at the random-table bound there, #262).

| structure | extra VALU | candidates | distinct grid points | grid size | grid covered |
|---|---|---|---|---|---|
| v2-bs-x-x-x | 0 | 2000 | 817 | 7.34e+05 | 0.111 % |
| v4-bs-x-x-x | 0 | 1500 | 1494 | 2.34e+05 | 0.638 % |
| v2-bs-addsl-x-x | 1 | 2000 | 1888 | 2.28e+07 | 0.00829 % |
| v2-lut-x-x-x | 1 | 564 | 94 | 100 | 94 % |
| v2-perm-x-x-x | 1 | 2000 | 5 | 20 | 25 % |
| v4-lut-x-x-x | 1 | 576 | 72 | 75 | 96 % |
| v2-bs-addc-x-x | 2 | 2000 | 1676 | 5.88e+06 | 0.0285 % |
| v2-bs-addc-x-x-i | 2 | 2000 | 1917 | 2.35e+07 | 0.00816 % |
| v2-bs-addsl-addsl-x | 2 | 2000 | 1997 | 7.06e+08 | 0.000283 % |
| v2-bs-flip-x-x | 2 | 2000 | 1988 | 1.88e+08 | 0.00106 % |
| v2-bs-flip-x-x-i | 2 | 2000 | 1799 | 7.52e+08 | 0.000239 % |
| v2-bs-remad-x-x | 2 | 2000 | 1893 | 2.28e+07 | 0.00831 % |
| v2-bs-rot-x-x | 2 | 2000 | 1865 | 2.28e+07 | 0.00819 % |
| v2-bs-xors-x-x | 2 | 2000 | 1878 | 2.35e+07 | 0.00799 % |
| v2-bs-xors-x-x-i | 2 | 2000 | 1966 | 9.4e+07 | 0.00209 % |
| v2-bs-xsl-x-x | 2 | 2000 | 1880 | 2.28e+07 | 0.00826 % |
| v2-bs-xsr-x-x | 2 | 2000 | 1894 | 2.28e+07 | 0.00832 % |
| v2-lut-addsl-x-x | 2 | 600 | 533 | 3.1e+03 | 17.2 % |
| v2-perm-addsl-x-x | 2 | 2000 | 155 | 620 | 25 % |
| v4-lut-addsl-x-x | 2 | 600 | 520 | 2.32e+03 | 22.4 % |
| v2-bs-addc-addsl-x | 3 | 2000 | 1988 | 1.82e+08 | 0.00109 % |
| v2-bs-addc-addsl-x-i | 3 | 2000 | 1997 | 7.29e+08 | 0.000274 % |
| v2-bs-addsl-addc-x | 3 | 2000 | 1989 | 1.82e+08 | 0.00109 % |
| v2-bs-addsl-addc-x-i | 3 | 2000 | 1996 | 7.29e+08 | 0.000274 % |
| v2-bs-addsl-addsl-addsl | 3 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-flip-x | 3 | 2000 | 1999 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addsl-flip-x-i | 3 | 2000 | 1992 | 2.33e+10 | 8.54e-06 % |
| v2-bs-addsl-remad-x | 3 | 2000 | 1998 | 7.06e+08 | 0.000283 % |
| v2-bs-addsl-rot-x | 3 | 2000 | 1993 | 7.06e+08 | 0.000282 % |
| v2-bs-addsl-xors-x | 3 | 2000 | 1999 | 7.29e+08 | 0.000274 % |
| v2-bs-addsl-xors-x-i | 3 | 2000 | 1999 | 2.91e+09 | 6.86e-05 % |
| v2-bs-addsl-xsl-x | 3 | 2000 | 1993 | 7.06e+08 | 0.000282 % |
| v2-bs-addsl-xsr-x | 3 | 2000 | 1995 | 7.06e+08 | 0.000283 % |
| v2-bs-flip-addsl-x | 3 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-flip-addsl-x-i | 3 | 2000 | 1993 | 2.33e+10 | 8.55e-06 % |
| v2-bs-remad-addsl-x | 3 | 2000 | 1993 | 7.06e+08 | 0.000282 % |
| v2-bs-rot-addsl-x | 3 | 2000 | 1999 | 7.06e+08 | 0.000283 % |
| v2-bs-xors-addsl-x | 3 | 2000 | 1996 | 7.29e+08 | 0.000274 % |
| v2-bs-xors-addsl-x-i | 3 | 2000 | 1996 | 2.91e+09 | 6.85e-05 % |
| v2-bs-xsl-addsl-x | 3 | 2000 | 1999 | 7.06e+08 | 0.000283 % |
| v2-bs-xsr-addsl-x | 3 | 2000 | 1996 | 7.06e+08 | 0.000283 % |
| v2-lut-addc-x-x | 3 | 600 | 447 | 800 | 55.9 % |
| v2-lut-addc-x-x-i | 3 | 600 | 550 | 3.2e+03 | 17.2 % |
| v2-lut-addsl-addsl-x | 3 | 600 | 599 | 9.61e+04 | 0.623 % |
| v2-lut-flip-x-x | 3 | 600 | 594 | 2.56e+04 | 2.32 % |
| v2-lut-flip-x-x-i | 3 | 600 | 485 | 1.02e+05 | 0.474 % |
| v2-lut-remad-x-x | 3 | 600 | 554 | 3.1e+03 | 17.9 % |
| v2-lut-rot-x-x | 3 | 600 | 541 | 3.1e+03 | 17.5 % |
| v2-lut-xors-x-x | 3 | 600 | 522 | 3.2e+03 | 16.3 % |
| v2-lut-xors-x-x-i | 3 | 600 | 585 | 1.28e+04 | 4.57 % |
| v2-lut-xsl-x-x | 3 | 600 | 548 | 3.1e+03 | 17.7 % |
| v2-lut-xsr-x-x | 3 | 600 | 526 | 3.1e+03 | 17 % |
| v2-perm-addc-x-x | 3 | 2000 | 80 | 160 | 50 % |
| v2-perm-addc-x-x-i | 3 | 2000 | 314 | 640 | 49.1 % |
| v2-perm-addsl-addsl-x | 3 | 2000 | 1641 | 1.92e+04 | 8.54 % |
| v2-perm-flip-x-x | 3 | 2000 | 1004 | 5.12e+03 | 19.6 % |
| v2-perm-flip-x-x-i | 3 | 2000 | 80 | 2.05e+04 | 0.391 % |
| v2-perm-remad-x-x | 3 | 2000 | 155 | 620 | 25 % |
| v2-perm-rot-x-x | 3 | 2000 | 155 | 620 | 25 % |
| v2-perm-xors-x-x | 3 | 2000 | 160 | 640 | 25 % |
| v2-perm-xors-x-x-i | 3 | 2000 | 611 | 2.56e+03 | 23.9 % |
| v2-perm-xsl-x-x | 3 | 2000 | 155 | 620 | 25 % |
| v2-perm-xsr-x-x | 3 | 2000 | 155 | 620 | 25 % |
| v2w2madt-bs-x-x-x | 3 | 3000 | 2997 | 5.85e+05 | 0.512 % |
| v2w2madu-bs-x-x-x | 3 | 3000 | 2995 | 5.85e+05 | 0.512 % |
| v2w2rot-bs-x-x-x | 3 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v4-lut-addc-x-x | 3 | 576 | 487 | 600 | 81.2 % |
| v4-lut-addc-x-x-i | 3 | 600 | 553 | 2.4e+03 | 23 % |
| v4-lut-addsl-addsl-x | 3 | 600 | 599 | 7.21e+04 | 0.831 % |
| v4-lut-flip-x-x | 3 | 600 | 591 | 1.92e+04 | 3.08 % |
| v4-lut-flip-x-x-i | 3 | 600 | 460 | 7.68e+04 | 0.599 % |
| v4-lut-remad-x-x | 3 | 600 | 525 | 2.32e+03 | 22.6 % |
| v4-lut-rot-x-x | 3 | 600 | 532 | 2.32e+03 | 22.9 % |
| v4-lut-xors-x-x | 3 | 600 | 536 | 2.4e+03 | 22.3 % |
| v4-lut-xors-x-x-i | 3 | 600 | 584 | 9.6e+03 | 6.08 % |
| v4-lut-xsl-x-x | 3 | 600 | 531 | 2.32e+03 | 22.8 % |
| v4-lut-xsr-x-x | 3 | 600 | 537 | 2.32e+03 | 23.1 % |
| v4w2madt-bs-x-x-x | 3 | 1500 | 1499 | 2.61e+05 | 0.575 % |
| v4w2madu-bs-x-x-x | 3 | 1500 | 1499 | 2.61e+05 | 0.575 % |
| v4w2rot-bs-x-x-x | 3 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v2-bs-addc-addc-x | 4 | 2000 | 1951 | 4.7e+07 | 0.00415 % |
| v2-bs-addc-addc-x-i | 4 | 2000 | 1990 | 1.88e+08 | 0.00106 % |
| v2-bs-addc-addsl-addsl | 4 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-addsl-addsl-i | 4 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addc-flip-x | 4 | 2000 | 1994 | 1.5e+09 | 0.000133 % |
| v2-bs-addc-flip-x-i | 4 | 2000 | 1993 | 6.02e+09 | 3.31e-05 % |
| v2-bs-addc-remad-x | 4 | 2000 | 1988 | 1.82e+08 | 0.00109 % |
| v2-bs-addc-remad-x-i | 4 | 2000 | 2000 | 7.29e+08 | 0.000275 % |
| v2-bs-addc-rot-x | 4 | 2000 | 1981 | 1.82e+08 | 0.00109 % |
| v2-bs-addc-rot-x-i | 4 | 2000 | 1999 | 7.29e+08 | 0.000274 % |
| v2-bs-addc-xors-x | 4 | 2000 | 1985 | 1.88e+08 | 0.00106 % |
| v2-bs-addc-xors-x-i | 4 | 2000 | 1998 | 7.52e+08 | 0.000266 % |
| v2-bs-addc-xsl-x | 4 | 2000 | 1987 | 1.82e+08 | 0.00109 % |
| v2-bs-addc-xsl-x-i | 4 | 2000 | 1996 | 7.29e+08 | 0.000274 % |
| v2-bs-addc-xsr-x | 4 | 2000 | 1982 | 1.82e+08 | 0.00109 % |
| v2-bs-addc-xsr-x-i | 4 | 2000 | 1995 | 7.29e+08 | 0.000274 % |
| v2-bs-addsl-addc-addsl | 4 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-addc-addsl-i | 4 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-addsl-addc | 4 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-addsl-addc-i | 4 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-addsl-flip | 4 | 2000 | 2000 | 1.81e+11 | 1.11e-06 % |
| v2-bs-addsl-addsl-flip-i | 4 | 2000 | 2000 | 7.23e+11 | 2.77e-07 % |
| v2-bs-addsl-addsl-remad | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-addsl-rot | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-addsl-xors | 4 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-addsl-xors-i | 4 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-addsl-xsl | 4 | 2000 | 1999 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-addsl-xsr | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-flip-addsl | 4 | 2000 | 2000 | 1.81e+11 | 1.11e-06 % |
| v2-bs-addsl-flip-addsl-i | 4 | 2000 | 2000 | 7.23e+11 | 2.77e-07 % |
| v2-bs-addsl-remad-addsl | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-rot-addsl | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xors-addsl | 4 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xors-addsl-i | 4 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-xsl-addsl | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsr-addsl | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-flip-addc-x | 4 | 2000 | 1997 | 1.5e+09 | 0.000133 % |
| v2-bs-flip-addc-x-i | 4 | 2000 | 1993 | 6.02e+09 | 3.31e-05 % |
| v2-bs-flip-addsl-addsl | 4 | 2000 | 2000 | 1.81e+11 | 1.11e-06 % |
| v2-bs-flip-addsl-addsl-i | 4 | 2000 | 2000 | 7.23e+11 | 2.77e-07 % |
| v2-bs-flip-flip-x | 4 | 1997 | 1996 | 4.81e+10 | 4.15e-06 % |
| v2-bs-flip-flip-x-i | 4 | 1992 | 1915 | 1.93e+11 | 9.95e-07 % |
| v2-bs-flip-remad-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-flip-remad-x-i | 4 | 2000 | 1990 | 2.33e+10 | 8.54e-06 % |
| v2-bs-flip-rot-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-flip-rot-x-i | 4 | 2000 | 1998 | 2.33e+10 | 8.57e-06 % |
| v2-bs-flip-xors-x | 4 | 2000 | 2000 | 6.02e+09 | 3.32e-05 % |
| v2-bs-flip-xors-x-i | 4 | 2000 | 1999 | 2.41e+10 | 8.31e-06 % |
| v2-bs-flip-xsl-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-flip-xsl-x-i | 4 | 2000 | 1994 | 2.33e+10 | 8.55e-06 % |
| v2-bs-flip-xsr-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-flip-xsr-x-i | 4 | 2000 | 1986 | 2.33e+10 | 8.52e-06 % |
| v2-bs-remad-addc-x | 4 | 2000 | 1983 | 1.82e+08 | 0.00109 % |
| v2-bs-remad-addc-x-i | 4 | 2000 | 1994 | 7.29e+08 | 0.000274 % |
| v2-bs-remad-addsl-addsl | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-remad-flip-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-remad-flip-x-i | 4 | 2000 | 1992 | 2.33e+10 | 8.54e-06 % |
| v2-bs-remad-remad-x | 4 | 2000 | 1996 | 7.06e+08 | 0.000283 % |
| v2-bs-remad-rot-x | 4 | 2000 | 1994 | 7.06e+08 | 0.000283 % |
| v2-bs-remad-xors-x | 4 | 2000 | 1995 | 7.29e+08 | 0.000274 % |
| v2-bs-remad-xors-x-i | 4 | 2000 | 1999 | 2.91e+09 | 6.86e-05 % |
| v2-bs-remad-xsl-x | 4 | 2000 | 1998 | 7.06e+08 | 0.000283 % |
| v2-bs-remad-xsr-x | 4 | 2000 | 1998 | 7.06e+08 | 0.000283 % |
| v2-bs-rot-addc-x | 4 | 2000 | 1987 | 1.82e+08 | 0.00109 % |
| v2-bs-rot-addc-x-i | 4 | 2000 | 1997 | 7.29e+08 | 0.000274 % |
| v2-bs-rot-addsl-addsl | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-flip-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-rot-flip-x-i | 4 | 2000 | 1991 | 2.33e+10 | 8.54e-06 % |
| v2-bs-rot-remad-x | 4 | 2000 | 1994 | 7.06e+08 | 0.000283 % |
| v2-bs-rot-rot-x | 4 | 2000 | 1993 | 7.06e+08 | 0.000282 % |
| v2-bs-rot-xors-x | 4 | 2000 | 1996 | 7.29e+08 | 0.000274 % |
| v2-bs-rot-xors-x-i | 4 | 2000 | 2000 | 2.91e+09 | 6.86e-05 % |
| v2-bs-rot-xsl-x | 4 | 2000 | 1994 | 7.06e+08 | 0.000283 % |
| v2-bs-rot-xsr-x | 4 | 2000 | 1998 | 7.06e+08 | 0.000283 % |
| v2-bs-xors-addc-x | 4 | 2000 | 1992 | 1.88e+08 | 0.00106 % |
| v2-bs-xors-addc-x-i | 4 | 2000 | 1993 | 7.52e+08 | 0.000265 % |
| v2-bs-xors-addsl-addsl | 4 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xors-addsl-addsl-i | 4 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-flip-x | 4 | 2000 | 1999 | 6.02e+09 | 3.32e-05 % |
| v2-bs-xors-flip-x-i | 4 | 2000 | 2000 | 2.41e+10 | 8.31e-06 % |
| v2-bs-xors-remad-x | 4 | 2000 | 1996 | 7.29e+08 | 0.000274 % |
| v2-bs-xors-remad-x-i | 4 | 2000 | 1998 | 2.91e+09 | 6.86e-05 % |
| v2-bs-xors-rot-x | 4 | 2000 | 1997 | 7.29e+08 | 0.000274 % |
| v2-bs-xors-rot-x-i | 4 | 2000 | 1999 | 2.91e+09 | 6.86e-05 % |
| v2-bs-xors-xors-x | 4 | 2000 | 1994 | 7.52e+08 | 0.000265 % |
| v2-bs-xors-xors-x-i | 4 | 2000 | 2000 | 3.01e+09 | 6.65e-05 % |
| v2-bs-xors-xsl-x | 4 | 2000 | 1997 | 7.29e+08 | 0.000274 % |
| v2-bs-xors-xsl-x-i | 4 | 2000 | 1999 | 2.91e+09 | 6.86e-05 % |
| v2-bs-xors-xsr-x | 4 | 2000 | 1993 | 7.29e+08 | 0.000274 % |
| v2-bs-xors-xsr-x-i | 4 | 2000 | 1998 | 2.91e+09 | 6.86e-05 % |
| v2-bs-xsl-addc-x | 4 | 2000 | 1982 | 1.82e+08 | 0.00109 % |
| v2-bs-xsl-addc-x-i | 4 | 2000 | 1997 | 7.29e+08 | 0.000274 % |
| v2-bs-xsl-addsl-addsl | 4 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-flip-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-xsl-flip-x-i | 4 | 2000 | 1996 | 2.33e+10 | 8.56e-06 % |
| v2-bs-xsl-remad-x | 4 | 2000 | 1997 | 7.06e+08 | 0.000283 % |
| v2-bs-xsl-rot-x | 4 | 2000 | 1994 | 7.06e+08 | 0.000283 % |
| v2-bs-xsl-xors-x | 4 | 2000 | 1995 | 7.29e+08 | 0.000274 % |
| v2-bs-xsl-xors-x-i | 4 | 2000 | 2000 | 2.91e+09 | 6.86e-05 % |
| v2-bs-xsl-xsl-x | 4 | 2000 | 1997 | 7.06e+08 | 0.000283 % |
| v2-bs-xsl-xsr-x | 4 | 2000 | 1994 | 7.06e+08 | 0.000283 % |
| v2-bs-xsr-addc-x | 4 | 2000 | 1984 | 1.82e+08 | 0.00109 % |
| v2-bs-xsr-addc-x-i | 4 | 2000 | 1999 | 7.29e+08 | 0.000274 % |
| v2-bs-xsr-addsl-addsl | 4 | 2000 | 1999 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-flip-x | 4 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-xsr-flip-x-i | 4 | 2000 | 1993 | 2.33e+10 | 8.55e-06 % |
| v2-bs-xsr-remad-x | 4 | 2000 | 1998 | 7.06e+08 | 0.000283 % |
| v2-bs-xsr-rot-x | 4 | 2000 | 1997 | 7.06e+08 | 0.000283 % |
| v2-bs-xsr-xors-x | 4 | 2000 | 1999 | 7.29e+08 | 0.000274 % |
| v2-bs-xsr-xors-x-i | 4 | 2000 | 1999 | 2.91e+09 | 6.86e-05 % |
| v2-bs-xsr-xsl-x | 4 | 2000 | 1994 | 7.06e+08 | 0.000283 % |
| v2-bs-xsr-xsr-x | 4 | 2000 | 1998 | 7.06e+08 | 0.000283 % |
| v2-perm-addc-addsl-x | 4 | 2000 | 1125 | 4.96e+03 | 22.7 % |
| v2-perm-addc-addsl-x-i | 4 | 2000 | 1737 | 1.98e+04 | 8.76 % |
| v2-perm-addsl-addc-x | 4 | 2000 | 1174 | 4.96e+03 | 23.7 % |
| v2-perm-addsl-addc-x-i | 4 | 2000 | 1722 | 1.98e+04 | 8.68 % |
| v2-perm-addsl-addsl-addsl | 4 | 2000 | 1990 | 5.96e+05 | 0.334 % |
| v2-perm-addsl-flip-x | 4 | 2000 | 1959 | 1.59e+05 | 1.23 % |
| v2-perm-addsl-flip-x-i | 4 | 2000 | 1382 | 6.35e+05 | 0.218 % |
| v2-perm-addsl-remad-x | 4 | 2000 | 1624 | 1.92e+04 | 8.45 % |
| v2-perm-addsl-rot-x | 4 | 2000 | 1640 | 1.92e+04 | 8.53 % |
| v2-perm-addsl-xors-x | 4 | 2000 | 1642 | 1.98e+04 | 8.28 % |
| v2-perm-addsl-xors-x-i | 4 | 2000 | 1897 | 7.94e+04 | 2.39 % |
| v2-perm-addsl-xsl-x | 4 | 2000 | 1638 | 1.92e+04 | 8.52 % |
| v2-perm-addsl-xsr-x | 4 | 2000 | 1639 | 1.92e+04 | 8.53 % |
| v2-perm-flip-addsl-x | 4 | 2000 | 1949 | 1.59e+05 | 1.23 % |
| v2-perm-flip-addsl-x-i | 4 | 2000 | 1395 | 6.35e+05 | 0.22 % |
| v2-perm-remad-addsl-x | 4 | 2000 | 1638 | 1.92e+04 | 8.52 % |
| v2-perm-rot-addsl-x | 4 | 2000 | 1636 | 1.92e+04 | 8.51 % |
| v2-perm-xors-addsl-x | 4 | 2000 | 1651 | 1.98e+04 | 8.32 % |
| v2-perm-xors-addsl-x-i | 4 | 2000 | 1909 | 7.94e+04 | 2.41 % |
| v2-perm-xsl-addsl-x | 4 | 2000 | 1625 | 1.92e+04 | 8.45 % |
| v2-perm-xsr-addsl-x | 4 | 2000 | 1637 | 1.92e+04 | 8.52 % |
| v2w2madh-bs-x-x-x | 4 | 3000 | 3000 | 4.68e+06 | 0.0641 % |
| v2w2madt-bs-addsl-x-x | 4 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madu-bs-addsl-x-x | 4 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2rot-bs-addsl-x-x | 4 | 3000 | 3000 | 5.63e+08 | 0.000533 % |
| v4w2madh-bs-x-x-x | 4 | 1500 | 1500 | 2.09e+06 | 0.0719 % |
| v4w2madt-bs-addsl-x-x | 4 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madu-bs-addsl-x-x | 4 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2rot-bs-addsl-x-x | 4 | 1500 | 1500 | 2.5e+08 | 0.000599 % |
| v2-bs-addc-addc-addsl | 5 | 2000 | 1999 | 1.46e+09 | 0.000137 % |
| v2-bs-addc-addc-addsl-i | 5 | 2000 | 1999 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addc-addsl-addc | 5 | 2000 | 1999 | 1.46e+09 | 0.000137 % |
| v2-bs-addc-addsl-addc-i | 5 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addc-addsl-flip | 5 | 1913 | 1911 | 4.66e+10 | 4.1e-06 % |
| v2-bs-addc-addsl-flip-i | 5 | 1922 | 1919 | 1.87e+11 | 1.03e-06 % |
| v2-bs-addc-addsl-remad | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-addsl-remad-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addc-addsl-rot | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-addsl-rot-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addc-addsl-xors | 5 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addc-addsl-xors-i | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-addc-addsl-xsl | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-addsl-xsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addc-addsl-xsr | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-addsl-xsr-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addc-flip-addsl | 5 | 1928 | 1928 | 4.66e+10 | 4.13e-06 % |
| v2-bs-addc-flip-addsl-i | 5 | 1909 | 1906 | 1.87e+11 | 1.02e-06 % |
| v2-bs-addc-remad-addsl | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-remad-addsl-i | 5 | 2000 | 1999 | 2.26e+10 | 8.85e-06 % |
| v2-bs-addc-rot-addsl | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-rot-addsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addc-xors-addsl | 5 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addc-xors-addsl-i | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-addc-xsl-addsl | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-xsl-addsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addc-xsr-addsl | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addc-xsr-addsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-addc-addc | 5 | 2000 | 2000 | 1.46e+09 | 0.000137 % |
| v2-bs-addsl-addc-addc-i | 5 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addsl-addc-flip | 5 | 1924 | 1923 | 4.66e+10 | 4.12e-06 % |
| v2-bs-addsl-addc-flip-i | 5 | 1915 | 1913 | 1.87e+11 | 1.03e-06 % |
| v2-bs-addsl-addc-remad | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-addc-remad-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-addc-rot | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-addc-rot-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-addc-xors | 5 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addsl-addc-xors-i | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-addsl-addc-xsl | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-addc-xsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-addc-xsr | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-addc-xsr-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-flip-addc | 5 | 1922 | 1921 | 4.66e+10 | 4.12e-06 % |
| v2-bs-addsl-flip-addc-i | 5 | 1918 | 1914 | 1.87e+11 | 1.03e-06 % |
| v2-bs-addsl-flip-flip | 5 | 349 | 349 | 1.49e+12 | 2.34e-08 % |
| v2-bs-addsl-flip-flip-i | 5 | 386 | 383 | 5.97e+12 | 6.42e-09 % |
| v2-bs-addsl-flip-remad | 5 | 1931 | 1931 | 1.81e+11 | 1.07e-06 % |
| v2-bs-addsl-flip-remad-i | 5 | 1927 | 1921 | 7.23e+11 | 2.66e-07 % |
| v2-bs-addsl-flip-rot | 5 | 1926 | 1926 | 1.81e+11 | 1.07e-06 % |
| v2-bs-addsl-flip-rot-i | 5 | 1924 | 1922 | 7.23e+11 | 2.66e-07 % |
| v2-bs-addsl-flip-xors | 5 | 1912 | 1912 | 1.87e+11 | 1.03e-06 % |
| v2-bs-addsl-flip-xors-i | 5 | 1908 | 1907 | 7.46e+11 | 2.56e-07 % |
| v2-bs-addsl-flip-xsl | 5 | 1913 | 1913 | 1.81e+11 | 1.06e-06 % |
| v2-bs-addsl-flip-xsl-i | 5 | 1933 | 1928 | 7.23e+11 | 2.67e-07 % |
| v2-bs-addsl-flip-xsr | 5 | 1918 | 1918 | 1.81e+11 | 1.06e-06 % |
| v2-bs-addsl-flip-xsr-i | 5 | 1927 | 1926 | 7.23e+11 | 2.66e-07 % |
| v2-bs-addsl-remad-addc | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-remad-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-remad-flip | 5 | 1935 | 1934 | 1.81e+11 | 1.07e-06 % |
| v2-bs-addsl-remad-flip-i | 5 | 1933 | 1929 | 7.23e+11 | 2.67e-07 % |
| v2-bs-addsl-remad-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-remad-rot | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-remad-xors | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-remad-xors-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-remad-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-remad-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-rot-addc | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-rot-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-rot-flip | 5 | 1926 | 1926 | 1.81e+11 | 1.07e-06 % |
| v2-bs-addsl-rot-flip-i | 5 | 1921 | 1914 | 7.23e+11 | 2.65e-07 % |
| v2-bs-addsl-rot-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-rot-rot | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-rot-xors | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-rot-xors-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-rot-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-rot-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xors-addc | 5 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-addsl-xors-addc-i | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-addsl-xors-flip | 5 | 1913 | 1912 | 1.87e+11 | 1.03e-06 % |
| v2-bs-addsl-xors-flip-i | 5 | 1913 | 1913 | 7.46e+11 | 2.56e-07 % |
| v2-bs-addsl-xors-remad | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xors-remad-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-xors-rot | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xors-rot-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-xors-xors | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-addsl-xors-xors-i | 5 | 2000 | 2000 | 9.33e+10 | 2.14e-06 % |
| v2-bs-addsl-xors-xsl | 5 | 2000 | 1999 | 2.26e+10 | 8.85e-06 % |
| v2-bs-addsl-xors-xsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-xors-xsr | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xors-xsr-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-xsl-addc | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-xsl-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xsl-flip | 5 | 1911 | 1910 | 1.81e+11 | 1.06e-06 % |
| v2-bs-addsl-xsl-flip-i | 5 | 1911 | 1911 | 7.23e+11 | 2.64e-07 % |
| v2-bs-addsl-xsl-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsl-rot | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsl-xors | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xsl-xors-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-xsl-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsl-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsr-addc | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-addsl-xsr-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xsr-flip | 5 | 1921 | 1921 | 1.81e+11 | 1.06e-06 % |
| v2-bs-addsl-xsr-flip-i | 5 | 1911 | 1909 | 7.23e+11 | 2.64e-07 % |
| v2-bs-addsl-xsr-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsr-rot | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsr-xors | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-addsl-xsr-xors-i | 5 | 2000 | 1999 | 9.03e+10 | 2.21e-06 % |
| v2-bs-addsl-xsr-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-addsl-xsr-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-flip-addc-addsl | 5 | 1929 | 1929 | 4.66e+10 | 4.14e-06 % |
| v2-bs-flip-addc-addsl-i | 5 | 1913 | 1911 | 1.87e+11 | 1.02e-06 % |
| v2-bs-flip-addsl-addc | 5 | 1909 | 1909 | 4.66e+10 | 4.09e-06 % |
| v2-bs-flip-addsl-addc-i | 5 | 1918 | 1917 | 1.87e+11 | 1.03e-06 % |
| v2-bs-flip-addsl-flip | 5 | 345 | 345 | 1.49e+12 | 2.31e-08 % |
| v2-bs-flip-addsl-flip-i | 5 | 346 | 339 | 5.97e+12 | 5.68e-09 % |
| v2-bs-flip-addsl-remad | 5 | 1917 | 1915 | 1.81e+11 | 1.06e-06 % |
| v2-bs-flip-addsl-remad-i | 5 | 1916 | 1912 | 7.23e+11 | 2.65e-07 % |
| v2-bs-flip-addsl-rot | 5 | 1920 | 1919 | 1.81e+11 | 1.06e-06 % |
| v2-bs-flip-addsl-rot-i | 5 | 1916 | 1915 | 7.23e+11 | 2.65e-07 % |
| v2-bs-flip-addsl-xors | 5 | 1918 | 1918 | 1.87e+11 | 1.03e-06 % |
| v2-bs-flip-addsl-xors-i | 5 | 1917 | 1916 | 7.46e+11 | 2.57e-07 % |
| v2-bs-flip-addsl-xsl | 5 | 1922 | 1922 | 1.81e+11 | 1.06e-06 % |
| v2-bs-flip-addsl-xsl-i | 5 | 1925 | 1924 | 7.23e+11 | 2.66e-07 % |
| v2-bs-flip-addsl-xsr | 5 | 1919 | 1919 | 1.81e+11 | 1.06e-06 % |
| v2-bs-flip-addsl-xsr-i | 5 | 1918 | 1917 | 7.23e+11 | 2.65e-07 % |
| v2-bs-flip-flip-addsl | 5 | 353 | 353 | 1.49e+12 | 2.37e-08 % |
| v2-bs-flip-flip-addsl-i | 5 | 387 | 383 | 5.97e+12 | 6.42e-09 % |
| v2-bs-flip-remad-addsl | 5 | 1922 | 1922 | 1.81e+11 | 1.06e-06 % |
| v2-bs-flip-remad-addsl-i | 5 | 1911 | 1904 | 7.23e+11 | 2.63e-07 % |
| v2-bs-flip-rot-addsl | 5 | 1929 | 1929 | 1.81e+11 | 1.07e-06 % |
| v2-bs-flip-rot-addsl-i | 5 | 1925 | 1924 | 7.23e+11 | 2.66e-07 % |
| v2-bs-flip-xors-addsl | 5 | 1933 | 1933 | 1.87e+11 | 1.04e-06 % |
| v2-bs-flip-xors-addsl-i | 5 | 1926 | 1925 | 7.46e+11 | 2.58e-07 % |
| v2-bs-flip-xsl-addsl | 5 | 1916 | 1916 | 1.81e+11 | 1.06e-06 % |
| v2-bs-flip-xsl-addsl-i | 5 | 1908 | 1903 | 7.23e+11 | 2.63e-07 % |
| v2-bs-flip-xsr-addsl | 5 | 1927 | 1927 | 1.81e+11 | 1.07e-06 % |
| v2-bs-flip-xsr-addsl-i | 5 | 1928 | 1924 | 7.23e+11 | 2.66e-07 % |
| v2-bs-remad-addc-addsl | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-remad-addc-addsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-remad-addsl-addc | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-remad-addsl-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-remad-addsl-flip | 5 | 1935 | 1934 | 1.81e+11 | 1.07e-06 % |
| v2-bs-remad-addsl-flip-i | 5 | 1921 | 1918 | 7.23e+11 | 2.65e-07 % |
| v2-bs-remad-addsl-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-remad-addsl-rot | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-remad-addsl-xors | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-remad-addsl-xors-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-remad-addsl-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-remad-addsl-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-remad-flip-addsl | 5 | 1915 | 1915 | 1.81e+11 | 1.06e-06 % |
| v2-bs-remad-flip-addsl-i | 5 | 1926 | 1919 | 7.23e+11 | 2.66e-07 % |
| v2-bs-remad-remad-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-remad-rot-addsl | 5 | 2000 | 1998 | 2.19e+10 | 9.13e-06 % |
| v2-bs-remad-xors-addsl | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-remad-xors-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-remad-xsl-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-remad-xsr-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-addc-addsl | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-rot-addc-addsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-rot-addsl-addc | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-rot-addsl-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-rot-addsl-flip | 5 | 1933 | 1933 | 1.81e+11 | 1.07e-06 % |
| v2-bs-rot-addsl-flip-i | 5 | 1925 | 1921 | 7.23e+11 | 2.66e-07 % |
| v2-bs-rot-addsl-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-addsl-rot | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-addsl-xors | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-rot-addsl-xors-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-rot-addsl-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-addsl-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-flip-addsl | 5 | 1927 | 1927 | 1.81e+11 | 1.07e-06 % |
| v2-bs-rot-flip-addsl-i | 5 | 1927 | 1922 | 7.23e+11 | 2.66e-07 % |
| v2-bs-rot-remad-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-rot-addsl | 5 | 2000 | 1999 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-xors-addsl | 5 | 2000 | 1999 | 2.26e+10 | 8.85e-06 % |
| v2-bs-rot-xors-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-rot-xsl-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-rot-xsr-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xors-addc-addsl | 5 | 2000 | 2000 | 5.83e+09 | 3.43e-05 % |
| v2-bs-xors-addc-addsl-i | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-xors-addsl-addc | 5 | 2000 | 1999 | 5.83e+09 | 3.43e-05 % |
| v2-bs-xors-addsl-addc-i | 5 | 2000 | 1999 | 2.33e+10 | 8.57e-06 % |
| v2-bs-xors-addsl-flip | 5 | 1927 | 1927 | 1.87e+11 | 1.03e-06 % |
| v2-bs-xors-addsl-flip-i | 5 | 1920 | 1920 | 7.46e+11 | 2.57e-07 % |
| v2-bs-xors-addsl-remad | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xors-addsl-remad-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-addsl-rot | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xors-addsl-rot-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-addsl-xors | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-xors-addsl-xors-i | 5 | 2000 | 2000 | 9.33e+10 | 2.14e-06 % |
| v2-bs-xors-addsl-xsl | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xors-addsl-xsl-i | 5 | 2000 | 1999 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-addsl-xsr | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xors-addsl-xsr-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-flip-addsl | 5 | 1917 | 1917 | 1.87e+11 | 1.03e-06 % |
| v2-bs-xors-flip-addsl-i | 5 | 1920 | 1919 | 7.46e+11 | 2.57e-07 % |
| v2-bs-xors-remad-addsl | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xors-remad-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-rot-addsl | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xors-rot-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-xors-addsl | 5 | 2000 | 2000 | 2.33e+10 | 8.58e-06 % |
| v2-bs-xors-xors-addsl-i | 5 | 2000 | 2000 | 9.33e+10 | 2.14e-06 % |
| v2-bs-xors-xsl-addsl | 5 | 2000 | 1999 | 2.26e+10 | 8.85e-06 % |
| v2-bs-xors-xsl-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xors-xsr-addsl | 5 | 2000 | 1998 | 2.26e+10 | 8.85e-06 % |
| v2-bs-xors-xsr-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xsl-addc-addsl | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-xsl-addc-addsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xsl-addsl-addc | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-xsl-addsl-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xsl-addsl-flip | 5 | 1926 | 1926 | 1.81e+11 | 1.07e-06 % |
| v2-bs-xsl-addsl-flip-i | 5 | 1921 | 1917 | 7.23e+11 | 2.65e-07 % |
| v2-bs-xsl-addsl-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-addsl-rot | 5 | 2000 | 1999 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-addsl-xors | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xsl-addsl-xors-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xsl-addsl-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-addsl-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-flip-addsl | 5 | 1924 | 1924 | 1.81e+11 | 1.06e-06 % |
| v2-bs-xsl-flip-addsl-i | 5 | 1924 | 1922 | 7.23e+11 | 2.66e-07 % |
| v2-bs-xsl-remad-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-rot-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-xors-addsl | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xsl-xors-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xsl-xsl-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsl-xsr-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-addc-addsl | 5 | 2000 | 2000 | 5.65e+09 | 3.54e-05 % |
| v2-bs-xsr-addc-addsl-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xsr-addsl-addc | 5 | 2000 | 1999 | 5.65e+09 | 3.54e-05 % |
| v2-bs-xsr-addsl-addc-i | 5 | 2000 | 2000 | 2.26e+10 | 8.86e-06 % |
| v2-bs-xsr-addsl-flip | 5 | 1924 | 1923 | 1.81e+11 | 1.06e-06 % |
| v2-bs-xsr-addsl-flip-i | 5 | 1920 | 1918 | 7.23e+11 | 2.65e-07 % |
| v2-bs-xsr-addsl-remad | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-addsl-rot | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-addsl-xors | 5 | 2000 | 1999 | 2.26e+10 | 8.85e-06 % |
| v2-bs-xsr-addsl-xors-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xsr-addsl-xsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-addsl-xsr | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-flip-addsl | 5 | 1930 | 1927 | 1.81e+11 | 1.07e-06 % |
| v2-bs-xsr-flip-addsl-i | 5 | 1932 | 1926 | 7.23e+11 | 2.66e-07 % |
| v2-bs-xsr-remad-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-rot-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-xors-addsl | 5 | 2000 | 1999 | 2.26e+10 | 8.85e-06 % |
| v2-bs-xsr-xors-addsl-i | 5 | 2000 | 2000 | 9.03e+10 | 2.21e-06 % |
| v2-bs-xsr-xsl-addsl | 5 | 2000 | 1999 | 2.19e+10 | 9.14e-06 % |
| v2-bs-xsr-xsr-addsl | 5 | 2000 | 2000 | 2.19e+10 | 9.14e-06 % |
| v2-perm-addc-addc-x | 5 | 2000 | 732 | 1.28e+03 | 57.2 % |
| v2-perm-addc-addc-x-i | 5 | 2000 | 1416 | 5.12e+03 | 27.7 % |
| v2-perm-addc-addsl-addsl | 5 | 2000 | 1948 | 1.54e+05 | 1.27 % |
| v2-perm-addc-addsl-addsl-i | 5 | 2000 | 1986 | 6.15e+05 | 0.323 % |
| v2-perm-addc-flip-x | 5 | 1915 | 837 | 4.1e+04 | 2.04 % |
| v2-perm-addc-flip-x-i | 5 | 1931 | 315 | 1.64e+05 | 0.192 % |
| v2-perm-addc-remad-x | 5 | 2000 | 1122 | 4.96e+03 | 22.6 % |
| v2-perm-addc-remad-x-i | 5 | 2000 | 1722 | 1.98e+04 | 8.68 % |
| v2-perm-addc-rot-x | 5 | 2000 | 1168 | 4.96e+03 | 23.5 % |
| v2-perm-addc-rot-x-i | 5 | 2000 | 1773 | 1.98e+04 | 8.94 % |
| v2-perm-addc-xors-x | 5 | 2000 | 1154 | 5.12e+03 | 22.5 % |
| v2-perm-addc-xors-x-i | 5 | 2000 | 1728 | 2.05e+04 | 8.44 % |
| v2-perm-addc-xsl-x | 5 | 2000 | 1154 | 4.96e+03 | 23.3 % |
| v2-perm-addc-xsl-x-i | 5 | 2000 | 1729 | 1.98e+04 | 8.71 % |
| v2-perm-addc-xsr-x | 5 | 2000 | 1142 | 4.96e+03 | 23 % |
| v2-perm-addc-xsr-x-i | 5 | 2000 | 1743 | 1.98e+04 | 8.79 % |
| v2-perm-addsl-addc-addsl | 5 | 2000 | 1954 | 1.54e+05 | 1.27 % |
| v2-perm-addsl-addc-addsl-i | 5 | 2000 | 1991 | 6.15e+05 | 0.324 % |
| v2-perm-addsl-addsl-addc | 5 | 2000 | 1939 | 1.54e+05 | 1.26 % |
| v2-perm-addsl-addsl-addc-i | 5 | 2000 | 1992 | 6.15e+05 | 0.324 % |
| v2-perm-addsl-addsl-flip | 5 | 1917 | 1899 | 4.92e+06 | 0.0386 % |
| v2-perm-addsl-addsl-flip-i | 5 | 1914 | 1559 | 1.97e+07 | 0.00792 % |
| v2-perm-addsl-addsl-remad | 5 | 2000 | 1980 | 5.96e+05 | 0.332 % |
| v2-perm-addsl-addsl-rot | 5 | 2000 | 1985 | 5.96e+05 | 0.333 % |
| v2-perm-addsl-addsl-xors | 5 | 2000 | 1986 | 6.15e+05 | 0.323 % |
| v2-perm-addsl-addsl-xors-i | 5 | 2000 | 1995 | 2.46e+06 | 0.0811 % |
| v2-perm-addsl-addsl-xsl | 5 | 2000 | 1981 | 5.96e+05 | 0.332 % |
| v2-perm-addsl-addsl-xsr | 5 | 2000 | 1988 | 5.96e+05 | 0.334 % |
| v2-perm-addsl-flip-addsl | 5 | 1916 | 1894 | 4.92e+06 | 0.0385 % |
| v2-perm-addsl-flip-addsl-i | 5 | 1923 | 1595 | 1.97e+07 | 0.0081 % |
| v2-perm-addsl-remad-addsl | 5 | 2000 | 1986 | 5.96e+05 | 0.333 % |
| v2-perm-addsl-rot-addsl | 5 | 2000 | 1986 | 5.96e+05 | 0.333 % |
| v2-perm-addsl-xors-addsl | 5 | 2000 | 1989 | 6.15e+05 | 0.323 % |
| v2-perm-addsl-xors-addsl-i | 5 | 2000 | 1998 | 2.46e+06 | 0.0812 % |
| v2-perm-addsl-xsl-addsl | 5 | 2000 | 1994 | 5.96e+05 | 0.335 % |
| v2-perm-addsl-xsr-addsl | 5 | 2000 | 1984 | 5.96e+05 | 0.333 % |
| v2-perm-flip-addc-x | 5 | 1906 | 810 | 4.1e+04 | 1.98 % |
| v2-perm-flip-addc-x-i | 5 | 1908 | 316 | 1.64e+05 | 0.193 % |
| v2-perm-flip-addsl-addsl | 5 | 1922 | 1892 | 4.92e+06 | 0.0385 % |
| v2-perm-flip-addsl-addsl-i | 5 | 1923 | 1577 | 1.97e+07 | 0.00801 % |
| v2-perm-flip-flip-x | 5 | 366 | 328 | 1.31e+06 | 0.025 % |
| v2-perm-flip-flip-x-i | 5 | 362 | 10 | 5.24e+06 | 0.000191 % |
| v2-perm-flip-remad-x | 5 | 1906 | 1345 | 1.59e+05 | 0.847 % |
| v2-perm-flip-remad-x-i | 5 | 1928 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-flip-rot-x | 5 | 1932 | 1338 | 1.59e+05 | 0.843 % |
| v2-perm-flip-rot-x-i | 5 | 1924 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-flip-xors-x | 5 | 1920 | 1360 | 1.64e+05 | 0.83 % |
| v2-perm-flip-xors-x-i | 5 | 1925 | 606 | 6.55e+05 | 0.0925 % |
| v2-perm-flip-xsl-x | 5 | 1920 | 1360 | 1.59e+05 | 0.857 % |
| v2-perm-flip-xsl-x-i | 5 | 1920 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-flip-xsr-x | 5 | 1923 | 1341 | 1.59e+05 | 0.845 % |
| v2-perm-flip-xsr-x-i | 5 | 1911 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-remad-addc-x | 5 | 2000 | 1158 | 4.96e+03 | 23.3 % |
| v2-perm-remad-addc-x-i | 5 | 2000 | 1757 | 1.98e+04 | 8.86 % |
| v2-perm-remad-addsl-addsl | 5 | 2000 | 1989 | 5.96e+05 | 0.334 % |
| v2-perm-remad-flip-x | 5 | 1919 | 1356 | 1.59e+05 | 0.854 % |
| v2-perm-remad-flip-x-i | 5 | 1921 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-remad-remad-x | 5 | 2000 | 1650 | 1.92e+04 | 8.58 % |
| v2-perm-remad-rot-x | 5 | 2000 | 1644 | 1.92e+04 | 8.55 % |
| v2-perm-remad-xors-x | 5 | 2000 | 1644 | 1.98e+04 | 8.29 % |
| v2-perm-remad-xors-x-i | 5 | 2000 | 1884 | 7.94e+04 | 2.37 % |
| v2-perm-remad-xsl-x | 5 | 2000 | 1631 | 1.92e+04 | 8.49 % |
| v2-perm-remad-xsr-x | 5 | 2000 | 1628 | 1.92e+04 | 8.47 % |
| v2-perm-rot-addc-x | 5 | 2000 | 1167 | 4.96e+03 | 23.5 % |
| v2-perm-rot-addc-x-i | 5 | 2000 | 1711 | 1.98e+04 | 8.62 % |
| v2-perm-rot-addsl-addsl | 5 | 2000 | 1990 | 5.96e+05 | 0.334 % |
| v2-perm-rot-flip-x | 5 | 1908 | 1328 | 1.59e+05 | 0.837 % |
| v2-perm-rot-flip-x-i | 5 | 1919 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-rot-remad-x | 5 | 2000 | 1641 | 1.92e+04 | 8.54 % |
| v2-perm-rot-rot-x | 5 | 2000 | 1642 | 1.92e+04 | 8.54 % |
| v2-perm-rot-xors-x | 5 | 2000 | 1635 | 1.98e+04 | 8.24 % |
| v2-perm-rot-xors-x-i | 5 | 2000 | 1905 | 7.94e+04 | 2.4 % |
| v2-perm-rot-xsl-x | 5 | 2000 | 1647 | 1.92e+04 | 8.57 % |
| v2-perm-rot-xsr-x | 5 | 2000 | 1659 | 1.92e+04 | 8.63 % |
| v2-perm-xors-addc-x | 5 | 2000 | 1162 | 5.12e+03 | 22.7 % |
| v2-perm-xors-addc-x-i | 5 | 2000 | 1718 | 2.05e+04 | 8.39 % |
| v2-perm-xors-addsl-addsl | 5 | 2000 | 1988 | 6.15e+05 | 0.323 % |
| v2-perm-xors-addsl-addsl-i | 5 | 2000 | 1998 | 2.46e+06 | 0.0812 % |
| v2-perm-xors-flip-x | 5 | 1898 | 1359 | 1.64e+05 | 0.829 % |
| v2-perm-xors-flip-x-i | 5 | 1928 | 614 | 6.55e+05 | 0.0937 % |
| v2-perm-xors-remad-x | 5 | 2000 | 1660 | 1.98e+04 | 8.37 % |
| v2-perm-xors-remad-x-i | 5 | 2000 | 1899 | 7.94e+04 | 2.39 % |
| v2-perm-xors-rot-x | 5 | 2000 | 1644 | 1.98e+04 | 8.29 % |
| v2-perm-xors-rot-x-i | 5 | 2000 | 1868 | 7.94e+04 | 2.35 % |
| v2-perm-xors-xors-x | 5 | 2000 | 1664 | 2.05e+04 | 8.12 % |
| v2-perm-xors-xors-x-i | 5 | 2000 | 1918 | 8.19e+04 | 2.34 % |
| v2-perm-xors-xsl-x | 5 | 2000 | 1620 | 1.98e+04 | 8.17 % |
| v2-perm-xors-xsl-x-i | 5 | 2000 | 1911 | 7.94e+04 | 2.41 % |
| v2-perm-xors-xsr-x | 5 | 2000 | 1663 | 1.98e+04 | 8.38 % |
| v2-perm-xors-xsr-x-i | 5 | 2000 | 1902 | 7.94e+04 | 2.4 % |
| v2-perm-xsl-addc-x | 5 | 2000 | 1138 | 4.96e+03 | 22.9 % |
| v2-perm-xsl-addc-x-i | 5 | 2000 | 1741 | 1.98e+04 | 8.78 % |
| v2-perm-xsl-addsl-addsl | 5 | 2000 | 1987 | 5.96e+05 | 0.333 % |
| v2-perm-xsl-flip-x | 5 | 1917 | 1338 | 1.59e+05 | 0.843 % |
| v2-perm-xsl-flip-x-i | 5 | 1928 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-xsl-remad-x | 5 | 2000 | 1646 | 1.92e+04 | 8.56 % |
| v2-perm-xsl-rot-x | 5 | 2000 | 1638 | 1.92e+04 | 8.52 % |
| v2-perm-xsl-xors-x | 5 | 2000 | 1625 | 1.98e+04 | 8.19 % |
| v2-perm-xsl-xors-x-i | 5 | 2000 | 1909 | 7.94e+04 | 2.41 % |
| v2-perm-xsl-xsl-x | 5 | 2000 | 1615 | 1.92e+04 | 8.4 % |
| v2-perm-xsl-xsr-x | 5 | 2000 | 1624 | 1.92e+04 | 8.45 % |
| v2-perm-xsr-addc-x | 5 | 2000 | 1174 | 4.96e+03 | 23.7 % |
| v2-perm-xsr-addc-x-i | 5 | 2000 | 1736 | 1.98e+04 | 8.75 % |
| v2-perm-xsr-addsl-addsl | 5 | 2000 | 1991 | 5.96e+05 | 0.334 % |
| v2-perm-xsr-flip-x | 5 | 1920 | 1360 | 1.59e+05 | 0.857 % |
| v2-perm-xsr-flip-x-i | 5 | 1929 | 155 | 6.35e+05 | 0.0244 % |
| v2-perm-xsr-remad-x | 5 | 2000 | 1649 | 1.92e+04 | 8.58 % |
| v2-perm-xsr-rot-x | 5 | 2000 | 1654 | 1.92e+04 | 8.61 % |
| v2-perm-xsr-xors-x | 5 | 2000 | 1623 | 1.98e+04 | 8.18 % |
| v2-perm-xsr-xors-x-i | 5 | 2000 | 1898 | 7.94e+04 | 2.39 % |
| v2-perm-xsr-xsl-x | 5 | 2000 | 1654 | 1.92e+04 | 8.61 % |
| v2-perm-xsr-xsr-x | 5 | 2000 | 1647 | 1.92e+04 | 8.57 % |
| v2w2madh-bs-addsl-x-x | 5 | 3000 | 3000 | 1.45e+08 | 0.00207 % |
| v2w2madt-bs-addc-x-x | 5 | 3000 | 2999 | 4.68e+06 | 0.064 % |
| v2w2madt-bs-addc-x-x-i | 5 | 3000 | 3000 | 1.87e+07 | 0.016 % |
| v2w2madt-bs-addsl-addsl-x | 5 | 3000 | 3000 | 5.63e+08 | 0.000533 % |
| v2w2madt-bs-flip-x-x | 5 | 2881 | 2881 | 1.5e+08 | 0.00192 % |
| v2w2madt-bs-flip-x-x-i | 5 | 2883 | 2880 | 5.99e+08 | 0.00048 % |
| v2w2madt-bs-remad-x-x | 5 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madt-bs-rot-x-x | 5 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madt-bs-xors-x-x | 5 | 3000 | 3000 | 1.87e+07 | 0.016 % |
| v2w2madt-bs-xors-x-x-i | 5 | 3000 | 3000 | 7.49e+07 | 0.004 % |
| v2w2madt-bs-xsl-x-x | 5 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madt-bs-xsr-x-x | 5 | 3000 | 2998 | 1.81e+07 | 0.0165 % |
| v2w2madt-perm-x-x-x | 5 | 3000 | 25 | 40 | 62.5 % |
| v2w2madu-bs-addc-x-x | 5 | 3000 | 3000 | 4.68e+06 | 0.0641 % |
| v2w2madu-bs-addc-x-x-i | 5 | 3000 | 3000 | 1.87e+07 | 0.016 % |
| v2w2madu-bs-addsl-addsl-x | 5 | 3000 | 3000 | 5.63e+08 | 0.000533 % |
| v2w2madu-bs-flip-x-x | 5 | 2879 | 2879 | 1.5e+08 | 0.00192 % |
| v2w2madu-bs-flip-x-x-i | 5 | 2889 | 2884 | 5.99e+08 | 0.000481 % |
| v2w2madu-bs-remad-x-x | 5 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madu-bs-rot-x-x | 5 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madu-bs-xors-x-x | 5 | 3000 | 2999 | 1.87e+07 | 0.016 % |
| v2w2madu-bs-xors-x-x-i | 5 | 3000 | 3000 | 7.49e+07 | 0.004 % |
| v2w2madu-bs-xsl-x-x | 5 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madu-bs-xsr-x-x | 5 | 3000 | 3000 | 1.81e+07 | 0.0165 % |
| v2w2madu-perm-x-x-x | 5 | 3000 | 25 | 40 | 62.5 % |
| v2w2rot-bs-addc-x-x | 5 | 3000 | 3000 | 1.45e+08 | 0.00207 % |
| v2w2rot-bs-addc-x-x-i | 5 | 3000 | 3000 | 5.81e+08 | 0.000517 % |
| v2w2rot-bs-addsl-addsl-x | 5 | 3000 | 3000 | 1.74e+10 | 1.72e-05 % |
| v2w2rot-bs-flip-x-x | 5 | 2883 | 2883 | 4.65e+09 | 6.21e-05 % |
| v2w2rot-bs-flip-x-x-i | 5 | 2877 | 2877 | 1.86e+10 | 1.55e-05 % |
| v2w2rot-bs-remad-x-x | 5 | 3000 | 3000 | 5.63e+08 | 0.000533 % |
| v2w2rot-bs-rot-x-x | 5 | 3000 | 3000 | 5.63e+08 | 0.000533 % |
| v2w2rot-bs-xors-x-x | 5 | 3000 | 3000 | 5.81e+08 | 0.000517 % |
| v2w2rot-bs-xors-x-x-i | 5 | 3000 | 3000 | 2.32e+09 | 0.000129 % |
| v2w2rot-bs-xsl-x-x | 5 | 3000 | 3000 | 5.63e+08 | 0.000533 % |
| v2w2rot-bs-xsr-x-x | 5 | 3000 | 3000 | 5.63e+08 | 0.000533 % |
| v2w2rot-perm-x-x-x | 5 | 3000 | 659 | 1.24e+03 | 53.1 % |
| v4w2madh-bs-addsl-x-x | 5 | 1500 | 1500 | 6.46e+07 | 0.00232 % |
| v4w2madt-bs-addc-x-x | 5 | 1500 | 1500 | 2.09e+06 | 0.0719 % |
| v4w2madt-bs-addc-x-x-i | 5 | 1500 | 1500 | 8.34e+06 | 0.018 % |
| v4w2madt-bs-addsl-addsl-x | 5 | 1500 | 1500 | 2.5e+08 | 0.000599 % |
| v4w2madt-bs-flip-x-x | 5 | 1500 | 1500 | 6.67e+07 | 0.00225 % |
| v4w2madt-bs-flip-x-x-i | 5 | 1500 | 1500 | 2.67e+08 | 0.000562 % |
| v4w2madt-bs-remad-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madt-bs-rot-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madt-bs-xors-x-x | 5 | 1500 | 1500 | 8.34e+06 | 0.018 % |
| v4w2madt-bs-xors-x-x-i | 5 | 1500 | 1499 | 3.34e+07 | 0.00449 % |
| v4w2madt-bs-xsl-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madt-bs-xsr-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madt-perm-x-x-x | 5 | 1500 | 25 | 40 | 62.5 % |
| v4w2madu-bs-addc-x-x | 5 | 1500 | 1500 | 2.09e+06 | 0.0719 % |
| v4w2madu-bs-addc-x-x-i | 5 | 1500 | 1500 | 8.34e+06 | 0.018 % |
| v4w2madu-bs-addsl-addsl-x | 5 | 1500 | 1500 | 2.5e+08 | 0.000599 % |
| v4w2madu-bs-flip-x-x | 5 | 1500 | 1500 | 6.67e+07 | 0.00225 % |
| v4w2madu-bs-flip-x-x-i | 5 | 1500 | 1500 | 2.67e+08 | 0.000562 % |
| v4w2madu-bs-remad-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madu-bs-rot-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madu-bs-xors-x-x | 5 | 1500 | 1500 | 8.34e+06 | 0.018 % |
| v4w2madu-bs-xors-x-x-i | 5 | 1500 | 1500 | 3.34e+07 | 0.0045 % |
| v4w2madu-bs-xsl-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madu-bs-xsr-x-x | 5 | 1500 | 1500 | 8.08e+06 | 0.0186 % |
| v4w2madu-perm-x-x-x | 5 | 1500 | 25 | 40 | 62.5 % |
| v4w2rot-bs-addc-x-x | 5 | 1500 | 1500 | 6.46e+07 | 0.00232 % |
| v4w2rot-bs-addc-x-x-i | 5 | 1500 | 1500 | 2.59e+08 | 0.00058 % |
| v4w2rot-bs-addsl-addsl-x | 5 | 1500 | 1500 | 7.76e+09 | 1.93e-05 % |
| v4w2rot-bs-flip-x-x | 5 | 1500 | 1500 | 2.07e+09 | 7.25e-05 % |
| v4w2rot-bs-flip-x-x-i | 5 | 1500 | 1500 | 8.27e+09 | 1.81e-05 % |
| v4w2rot-bs-remad-x-x | 5 | 1500 | 1500 | 2.5e+08 | 0.000599 % |
| v4w2rot-bs-rot-x-x | 5 | 1500 | 1500 | 2.5e+08 | 0.000599 % |
| v4w2rot-bs-xors-x-x | 5 | 1500 | 1500 | 2.59e+08 | 0.00058 % |
| v4w2rot-bs-xors-x-x-i | 5 | 1500 | 1500 | 1.03e+09 | 0.000145 % |
| v4w2rot-bs-xsl-x-x | 5 | 1500 | 1500 | 2.5e+08 | 0.000599 % |
| v4w2rot-bs-xsr-x-x | 5 | 1500 | 1500 | 2.5e+08 | 0.000599 % |
| v4w2rot-perm-x-x-x | 5 | 1500 | 525 | 1.24e+03 | 42.3 % |
| v4w2madh-bs-addc-x-x | 6 | 1500 | 1500 | 1.67e+07 | 0.00899 % |
| v4w2madh-bs-addc-x-x-i | 6 | 1500 | 1500 | 6.67e+07 | 0.00225 % |
| v4w2madh-bs-addsl-addsl-x | 6 | 1500 | 1500 | 2e+09 | 7.49e-05 % |
| v4w2madh-bs-flip-x-x | 6 | 1500 | 1500 | 5.34e+08 | 0.000281 % |
| v4w2madh-bs-flip-x-x-i | 6 | 1500 | 1500 | 2.14e+09 | 7.03e-05 % |
| v4w2madh-bs-remad-x-x | 6 | 1500 | 1500 | 6.46e+07 | 0.00232 % |
| v4w2madh-bs-rot-x-x | 6 | 1500 | 1500 | 6.46e+07 | 0.00232 % |
| v4w2madh-bs-xors-x-x | 6 | 1500 | 1500 | 6.67e+07 | 0.00225 % |
| v4w2madh-bs-xors-x-x-i | 6 | 1500 | 1500 | 2.67e+08 | 0.000562 % |
| v4w2madh-bs-xsl-x-x | 6 | 1500 | 1500 | 6.46e+07 | 0.00232 % |
| v4w2madh-bs-xsr-x-x | 6 | 1500 | 1500 | 6.46e+07 | 0.00232 % |
| v4w2madh-perm-x-x-x | 6 | 1500 | 192 | 320 | 60 % |
| v4w2madt-perm-addsl-x-x | 6 | 1500 | 539 | 1.24e+03 | 43.5 % |
| v4w2madu-perm-addsl-x-x | 6 | 1500 | 510 | 1.24e+03 | 41.1 % |
| v4w2rot-perm-addsl-x-x | 6 | 1500 | 1435 | 3.84e+04 | 3.73 % |
| v4w3madt-bs-x-x-x | 6 | 1500 | 1494 | 1.01e+05 | 1.48 % |
| v4w3madu-bs-x-x-x | 6 | 1500 | 1498 | 1.01e+05 | 1.48 % |
| v4w3rot-bs-x-x-x | 6 | 1500 | 1499 | 3.14e+06 | 0.0478 % |
| v4w2madh-perm-addsl-x-x | 7 | 1500 | 1220 | 9.92e+03 | 12.3 % |
| v4w2madt-perm-addc-x-x | 7 | 1500 | 300 | 320 | 93.8 % |
| v4w2madt-perm-addc-x-x-i | 7 | 1500 | 691 | 1.28e+03 | 54 % |
| v4w2madt-perm-addsl-addsl-x | 7 | 1500 | 1399 | 3.84e+04 | 3.64 % |
| v4w2madt-perm-flip-x-x | 7 | 1500 | 1202 | 1.02e+04 | 11.7 % |
| v4w2madt-perm-flip-x-x-i | 7 | 1500 | 342 | 4.1e+04 | 0.835 % |
| v4w2madt-perm-remad-x-x | 7 | 1500 | 527 | 1.24e+03 | 42.5 % |
| v4w2madt-perm-rot-x-x | 7 | 1500 | 524 | 1.24e+03 | 42.3 % |
| v4w2madt-perm-xors-x-x | 7 | 1500 | 536 | 1.28e+03 | 41.9 % |
| v4w2madt-perm-xors-x-x-i | 7 | 1500 | 1029 | 5.12e+03 | 20.1 % |
| v4w2madt-perm-xsl-x-x | 7 | 1500 | 511 | 1.24e+03 | 41.2 % |
| v4w2madt-perm-xsr-x-x | 7 | 1500 | 496 | 1.24e+03 | 40 % |
| v4w2madu-perm-addc-x-x | 7 | 1500 | 308 | 320 | 96.2 % |
| v4w2madu-perm-addc-x-x-i | 7 | 1500 | 686 | 1.28e+03 | 53.6 % |
| v4w2madu-perm-addsl-addsl-x | 7 | 1500 | 1410 | 3.84e+04 | 3.67 % |
| v4w2madu-perm-flip-x-x | 7 | 1500 | 1206 | 1.02e+04 | 11.8 % |
| v4w2madu-perm-flip-x-x-i | 7 | 1500 | 354 | 4.1e+04 | 0.864 % |
| v4w2madu-perm-remad-x-x | 7 | 1500 | 525 | 1.24e+03 | 42.3 % |
| v4w2madu-perm-rot-x-x | 7 | 1500 | 515 | 1.24e+03 | 41.5 % |
| v4w2madu-perm-xors-x-x | 7 | 1500 | 538 | 1.28e+03 | 42 % |
| v4w2madu-perm-xors-x-x-i | 7 | 1500 | 1022 | 5.12e+03 | 20 % |
| v4w2madu-perm-xsl-x-x | 7 | 1500 | 531 | 1.24e+03 | 42.8 % |
| v4w2madu-perm-xsr-x-x | 7 | 1500 | 520 | 1.24e+03 | 41.9 % |
| v4w2rot-perm-addc-x-x | 7 | 1500 | 1240 | 9.92e+03 | 12.5 % |
| v4w2rot-perm-addc-x-x-i | 7 | 1500 | 1440 | 3.97e+04 | 3.63 % |
| v4w2rot-perm-addsl-addsl-x | 7 | 1500 | 1498 | 1.19e+06 | 0.126 % |
| v4w2rot-perm-flip-x-x | 7 | 1500 | 1493 | 3.17e+05 | 0.47 % |
| v4w2rot-perm-flip-x-x-i | 7 | 1500 | 1337 | 1.27e+06 | 0.105 % |
| v4w2rot-perm-remad-x-x | 7 | 1500 | 1418 | 3.84e+04 | 3.69 % |
| v4w2rot-perm-rot-x-x | 7 | 1500 | 1401 | 3.84e+04 | 3.64 % |
| v4w2rot-perm-xors-x-x | 7 | 1500 | 1414 | 3.97e+04 | 3.56 % |
| v4w2rot-perm-xors-x-x-i | 7 | 1500 | 1484 | 1.59e+05 | 0.935 % |
| v4w2rot-perm-xsl-x-x | 7 | 1500 | 1419 | 3.84e+04 | 3.69 % |
| v4w2rot-perm-xsr-x-x | 7 | 1500 | 1405 | 3.84e+04 | 3.66 % |
| v4w3madt-bs-addsl-x-x | 7 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3madu-bs-addsl-x-x | 7 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3rot-bs-addsl-x-x | 7 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w2madh-perm-addc-x-x | 8 | 1500 | 885 | 2.56e+03 | 34.6 % |
| v4w2madh-perm-addc-x-x-i | 8 | 1500 | 1285 | 1.02e+04 | 12.5 % |
| v4w2madh-perm-addsl-addsl-x | 8 | 1500 | 1488 | 3.08e+05 | 0.484 % |
| v4w2madh-perm-flip-x-x | 8 | 1500 | 1464 | 8.19e+04 | 1.79 % |
| v4w2madh-perm-flip-x-x-i | 8 | 1500 | 1001 | 3.28e+05 | 0.305 % |
| v4w2madh-perm-remad-x-x | 8 | 1500 | 1225 | 9.92e+03 | 12.3 % |
| v4w2madh-perm-rot-x-x | 8 | 1500 | 1212 | 9.92e+03 | 12.2 % |
| v4w2madh-perm-xors-x-x | 8 | 1500 | 1229 | 1.02e+04 | 12 % |
| v4w2madh-perm-xors-x-x-i | 8 | 1500 | 1415 | 4.1e+04 | 3.45 % |
| v4w2madh-perm-xsl-x-x | 8 | 1500 | 1224 | 9.92e+03 | 12.3 % |
| v4w2madh-perm-xsr-x-x | 8 | 1500 | 1196 | 9.92e+03 | 12.1 % |
| v4w3madh-bs-x-x-x | 8 | 1500 | 1500 | 8.1e+05 | 0.185 % |
| v4w3madt-bs-addc-x-x | 8 | 1500 | 1500 | 8.1e+05 | 0.185 % |
| v4w3madt-bs-addc-x-x-i | 8 | 1500 | 1500 | 3.24e+06 | 0.0463 % |
| v4w3madt-bs-addsl-addsl-x | 8 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3madt-bs-flip-x-x | 8 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w3madt-bs-flip-x-x-i | 8 | 1500 | 1500 | 1.04e+08 | 0.00145 % |
| v4w3madt-bs-remad-x-x | 8 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3madt-bs-rot-x-x | 8 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3madt-bs-xors-x-x | 8 | 1500 | 1500 | 3.24e+06 | 0.0463 % |
| v4w3madt-bs-xors-x-x-i | 8 | 1500 | 1500 | 1.3e+07 | 0.0116 % |
| v4w3madt-bs-xsl-x-x | 8 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3madt-bs-xsr-x-x | 8 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3madu-bs-addc-x-x | 8 | 1500 | 1500 | 8.1e+05 | 0.185 % |
| v4w3madu-bs-addc-x-x-i | 8 | 1500 | 1500 | 3.24e+06 | 0.0463 % |
| v4w3madu-bs-addsl-addsl-x | 8 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3madu-bs-flip-x-x | 8 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w3madu-bs-flip-x-x-i | 8 | 1500 | 1499 | 1.04e+08 | 0.00145 % |
| v4w3madu-bs-remad-x-x | 8 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3madu-bs-rot-x-x | 8 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3madu-bs-xors-x-x | 8 | 1500 | 1500 | 3.24e+06 | 0.0463 % |
| v4w3madu-bs-xors-x-x-i | 8 | 1500 | 1500 | 1.3e+07 | 0.0116 % |
| v4w3madu-bs-xsl-x-x | 8 | 1500 | 1498 | 3.14e+06 | 0.0477 % |
| v4w3madu-bs-xsr-x-x | 8 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w3rot-bs-addc-x-x | 8 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w3rot-bs-addc-x-x-i | 8 | 1500 | 1500 | 1e+08 | 0.00149 % |
| v4w3rot-bs-addsl-addsl-x | 8 | 1500 | 1500 | 3.02e+09 | 4.97e-05 % |
| v4w3rot-bs-flip-x-x | 8 | 1500 | 1500 | 8.04e+08 | 0.000187 % |
| v4w3rot-bs-flip-x-x-i | 8 | 1500 | 1500 | 3.21e+09 | 4.67e-05 % |
| v4w3rot-bs-remad-x-x | 8 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3rot-bs-rot-x-x | 8 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3rot-bs-xors-x-x | 8 | 1500 | 1500 | 1e+08 | 0.00149 % |
| v4w3rot-bs-xors-x-x-i | 8 | 1500 | 1500 | 4.02e+08 | 0.000373 % |
| v4w3rot-bs-xsl-x-x | 8 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3rot-bs-xsr-x-x | 8 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3madh-bs-addsl-x-x | 9 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w3madt-perm-x-x-x | 9 | 1500 | 124 | 40 | 310 % |
| v4w3madu-perm-x-x-x | 9 | 1500 | 124 | 40 | 310 % |
| v4w3rot-perm-x-x-x | 9 | 1500 | 704 | 1.24e+03 | 56.8 % |
| v4w4madt-bs-x-x-x | 9 | 1500 | 1492 | 1.01e+05 | 1.47 % |
| v4w4madu-bs-x-x-x | 9 | 1500 | 1498 | 1.01e+05 | 1.48 % |
| v4w4rot-bs-x-x-x | 9 | 1500 | 1499 | 3.14e+06 | 0.0478 % |
| v4w3madh-bs-addc-x-x | 10 | 1500 | 1500 | 6.48e+06 | 0.0231 % |
| v4w3madh-bs-addc-x-x-i | 10 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w3madh-bs-addsl-addsl-x | 10 | 1500 | 1500 | 7.78e+08 | 0.000193 % |
| v4w3madh-bs-flip-x-x | 10 | 1500 | 1500 | 2.07e+08 | 0.000723 % |
| v4w3madh-bs-flip-x-x-i | 10 | 1500 | 1500 | 8.29e+08 | 0.000181 % |
| v4w3madh-bs-remad-x-x | 10 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w3madh-bs-rot-x-x | 10 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w3madh-bs-xors-x-x | 10 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w3madh-bs-xors-x-x-i | 10 | 1500 | 1500 | 1.04e+08 | 0.00145 % |
| v4w3madh-bs-xsl-x-x | 10 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w3madh-bs-xsr-x-x | 10 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w3madt-perm-addsl-x-x | 10 | 1500 | 717 | 1.24e+03 | 57.8 % |
| v4w3madu-perm-addsl-x-x | 10 | 1500 | 710 | 1.24e+03 | 57.3 % |
| v4w3rot-perm-addsl-x-x | 10 | 1500 | 1448 | 3.84e+04 | 3.77 % |
| v4w4madt-bs-addsl-x-x | 10 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4madu-bs-addsl-x-x | 10 | 1500 | 1499 | 3.14e+06 | 0.0478 % |
| v4w4rot-bs-addsl-x-x | 10 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3madh-perm-x-x-x | 11 | 1500 | 523 | 320 | 163 % |
| v4w3madt-perm-addc-x-x | 11 | 1500 | 591 | 320 | 185 % |
| v4w3madt-perm-addc-x-x-i | 11 | 1500 | 846 | 1.28e+03 | 66.1 % |
| v4w3madt-perm-addsl-addsl-x | 11 | 1500 | 1434 | 3.84e+04 | 3.73 % |
| v4w3madt-perm-flip-x-x | 11 | 1500 | 1299 | 1.02e+04 | 12.7 % |
| v4w3madt-perm-flip-x-x-i | 11 | 1500 | 680 | 4.1e+04 | 1.66 % |
| v4w3madt-perm-remad-x-x | 11 | 1500 | 712 | 1.24e+03 | 57.4 % |
| v4w3madt-perm-rot-x-x | 11 | 1500 | 722 | 1.24e+03 | 58.2 % |
| v4w3madt-perm-xors-x-x | 11 | 1500 | 742 | 1.28e+03 | 58 % |
| v4w3madt-perm-xors-x-x-i | 11 | 1500 | 1161 | 5.12e+03 | 22.7 % |
| v4w3madt-perm-xsl-x-x | 11 | 1500 | 707 | 1.24e+03 | 57 % |
| v4w3madt-perm-xsr-x-x | 11 | 1500 | 713 | 1.24e+03 | 57.5 % |
| v4w3madu-perm-addc-x-x | 11 | 1500 | 596 | 320 | 186 % |
| v4w3madu-perm-addc-x-x-i | 11 | 1500 | 866 | 1.28e+03 | 67.7 % |
| v4w3madu-perm-addsl-addsl-x | 11 | 1500 | 1422 | 3.84e+04 | 3.7 % |
| v4w3madu-perm-flip-x-x | 11 | 1500 | 1281 | 1.02e+04 | 12.5 % |
| v4w3madu-perm-flip-x-x-i | 11 | 1500 | 663 | 4.1e+04 | 1.62 % |
| v4w3madu-perm-remad-x-x | 11 | 1500 | 715 | 1.24e+03 | 57.7 % |
| v4w3madu-perm-rot-x-x | 11 | 1500 | 707 | 1.24e+03 | 57 % |
| v4w3madu-perm-xors-x-x | 11 | 1500 | 739 | 1.28e+03 | 57.7 % |
| v4w3madu-perm-xors-x-x-i | 11 | 1500 | 1165 | 5.12e+03 | 22.8 % |
| v4w3madu-perm-xsl-x-x | 11 | 1500 | 712 | 1.24e+03 | 57.4 % |
| v4w3madu-perm-xsr-x-x | 11 | 1500 | 710 | 1.24e+03 | 57.3 % |
| v4w3rot-perm-addc-x-x | 11 | 1500 | 1309 | 9.92e+03 | 13.2 % |
| v4w3rot-perm-addc-x-x-i | 11 | 1500 | 1451 | 3.97e+04 | 3.66 % |
| v4w3rot-perm-addsl-addsl-x | 11 | 1500 | 1496 | 1.19e+06 | 0.126 % |
| v4w3rot-perm-flip-x-x | 11 | 1500 | 1493 | 3.17e+05 | 0.47 % |
| v4w3rot-perm-flip-x-x-i | 11 | 1500 | 1391 | 1.27e+06 | 0.11 % |
| v4w3rot-perm-remad-x-x | 11 | 1500 | 1434 | 3.84e+04 | 3.73 % |
| v4w3rot-perm-rot-x-x | 11 | 1500 | 1438 | 3.84e+04 | 3.74 % |
| v4w3rot-perm-xors-x-x | 11 | 1500 | 1458 | 3.97e+04 | 3.67 % |
| v4w3rot-perm-xors-x-x-i | 11 | 1500 | 1488 | 1.59e+05 | 0.938 % |
| v4w3rot-perm-xsl-x-x | 11 | 1500 | 1434 | 3.84e+04 | 3.73 % |
| v4w3rot-perm-xsr-x-x | 11 | 1500 | 1444 | 3.84e+04 | 3.76 % |
| v4w4madt-bs-addc-x-x | 11 | 1500 | 1500 | 8.1e+05 | 0.185 % |
| v4w4madt-bs-addc-x-x-i | 11 | 1500 | 1500 | 3.24e+06 | 0.0463 % |
| v4w4madt-bs-addsl-addsl-x | 11 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w4madt-bs-flip-x-x | 11 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w4madt-bs-flip-x-x-i | 11 | 1500 | 1500 | 1.04e+08 | 0.00145 % |
| v4w4madt-bs-remad-x-x | 11 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4madt-bs-rot-x-x | 11 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4madt-bs-xors-x-x | 11 | 1500 | 1499 | 3.24e+06 | 0.0463 % |
| v4w4madt-bs-xors-x-x-i | 11 | 1500 | 1500 | 1.3e+07 | 0.0116 % |
| v4w4madt-bs-xsl-x-x | 11 | 1500 | 1498 | 3.14e+06 | 0.0477 % |
| v4w4madt-bs-xsr-x-x | 11 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4madu-bs-addc-x-x | 11 | 1500 | 1500 | 8.1e+05 | 0.185 % |
| v4w4madu-bs-addc-x-x-i | 11 | 1500 | 1500 | 3.24e+06 | 0.0463 % |
| v4w4madu-bs-addsl-addsl-x | 11 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w4madu-bs-flip-x-x | 11 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w4madu-bs-flip-x-x-i | 11 | 1500 | 1500 | 1.04e+08 | 0.00145 % |
| v4w4madu-bs-remad-x-x | 11 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4madu-bs-rot-x-x | 11 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4madu-bs-xors-x-x | 11 | 1500 | 1500 | 3.24e+06 | 0.0463 % |
| v4w4madu-bs-xors-x-x-i | 11 | 1500 | 1500 | 1.3e+07 | 0.0116 % |
| v4w4madu-bs-xsl-x-x | 11 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4madu-bs-xsr-x-x | 11 | 1500 | 1500 | 3.14e+06 | 0.0478 % |
| v4w4rot-bs-addc-x-x | 11 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w4rot-bs-addc-x-x-i | 11 | 1500 | 1500 | 1e+08 | 0.00149 % |
| v4w4rot-bs-addsl-addsl-x | 11 | 1500 | 1500 | 3.02e+09 | 4.97e-05 % |
| v4w4rot-bs-flip-x-x | 11 | 1500 | 1500 | 8.04e+08 | 0.000187 % |
| v4w4rot-bs-flip-x-x-i | 11 | 1500 | 1500 | 3.21e+09 | 4.67e-05 % |
| v4w4rot-bs-remad-x-x | 11 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w4rot-bs-rot-x-x | 11 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w4rot-bs-xors-x-x | 11 | 1500 | 1500 | 1e+08 | 0.00149 % |
| v4w4rot-bs-xors-x-x-i | 11 | 1500 | 1500 | 4.02e+08 | 0.000373 % |
| v4w4rot-bs-xsl-x-x | 11 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w4rot-bs-xsr-x-x | 11 | 1500 | 1500 | 9.73e+07 | 0.00154 % |
| v4w3madh-perm-addsl-x-x | 12 | 1500 | 1283 | 9.92e+03 | 12.9 % |
| v4w4madh-bs-x-x-x | 12 | 1500 | 1499 | 8.1e+05 | 0.185 % |
| v4w3madh-perm-addc-x-x | 13 | 1500 | 1075 | 2.56e+03 | 42 % |
| v4w3madh-perm-addc-x-x-i | 13 | 1500 | 1336 | 1.02e+04 | 13 % |
| v4w3madh-perm-addsl-addsl-x | 13 | 1500 | 1490 | 3.08e+05 | 0.485 % |
| v4w3madh-perm-flip-x-x | 13 | 1500 | 1475 | 8.19e+04 | 1.8 % |
| v4w3madh-perm-flip-x-x-i | 13 | 1500 | 1164 | 3.28e+05 | 0.355 % |
| v4w3madh-perm-remad-x-x | 13 | 1500 | 1284 | 9.92e+03 | 12.9 % |
| v4w3madh-perm-rot-x-x | 13 | 1500 | 1292 | 9.92e+03 | 13 % |
| v4w3madh-perm-xors-x-x | 13 | 1500 | 1317 | 1.02e+04 | 12.9 % |
| v4w3madh-perm-xors-x-x-i | 13 | 1500 | 1452 | 4.1e+04 | 3.54 % |
| v4w3madh-perm-xsl-x-x | 13 | 1500 | 1280 | 9.92e+03 | 12.9 % |
| v4w3madh-perm-xsr-x-x | 13 | 1500 | 1313 | 9.92e+03 | 13.2 % |
| v4w4madh-bs-addsl-x-x | 13 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w4madt-perm-x-x-x | 13 | 1500 | 446 | 40 | 1.12e+03 % |
| v4w4madu-perm-x-x-x | 13 | 1500 | 434 | 40 | 1.08e+03 % |
| v4w4rot-perm-x-x-x | 13 | 1500 | 764 | 1.24e+03 | 61.6 % |
| v4w4madh-bs-addc-x-x | 14 | 1500 | 1500 | 6.48e+06 | 0.0231 % |
| v4w4madh-bs-addc-x-x-i | 14 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w4madh-bs-addsl-addsl-x | 14 | 1500 | 1500 | 7.78e+08 | 0.000193 % |
| v4w4madh-bs-flip-x-x | 14 | 1500 | 1500 | 2.07e+08 | 0.000723 % |
| v4w4madh-bs-flip-x-x-i | 14 | 1500 | 1500 | 8.29e+08 | 0.000181 % |
| v4w4madh-bs-remad-x-x | 14 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w4madh-bs-rot-x-x | 14 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w4madh-bs-xors-x-x | 14 | 1500 | 1500 | 2.59e+07 | 0.00579 % |
| v4w4madh-bs-xors-x-x-i | 14 | 1500 | 1500 | 1.04e+08 | 0.00145 % |
| v4w4madh-bs-xsl-x-x | 14 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w4madh-bs-xsr-x-x | 14 | 1500 | 1500 | 2.51e+07 | 0.00597 % |
| v4w4madt-perm-addsl-x-x | 14 | 1500 | 763 | 1.24e+03 | 61.5 % |
| v4w4madu-perm-addsl-x-x | 14 | 1500 | 767 | 1.24e+03 | 61.9 % |
| v4w4rot-perm-addsl-x-x | 14 | 1500 | 1433 | 3.84e+04 | 3.73 % |
| v4w4madt-perm-addc-x-x | 15 | 1500 | 733 | 320 | 229 % |
| v4w4madt-perm-addc-x-x-i | 15 | 1500 | 915 | 1.28e+03 | 71.5 % |
| v4w4madt-perm-addsl-addsl-x | 15 | 1500 | 1454 | 3.84e+04 | 3.78 % |
| v4w4madt-perm-flip-x-x | 15 | 1436 | 779 | 1.02e+04 | 7.61 % |
| v4w4madt-perm-flip-x-x-i | 15 | 1435 | 416 | 4.1e+04 | 1.02 % |
| v4w4madt-perm-remad-x-x | 15 | 1500 | 763 | 1.24e+03 | 61.5 % |
| v4w4madt-perm-rot-x-x | 15 | 1500 | 758 | 1.24e+03 | 61.1 % |
| v4w4madt-perm-xors-x-x | 15 | 1500 | 792 | 1.28e+03 | 61.9 % |
| v4w4madt-perm-xors-x-x-i | 15 | 1500 | 1180 | 5.12e+03 | 23 % |
| v4w4madt-perm-xsl-x-x | 15 | 1500 | 765 | 1.24e+03 | 61.7 % |
| v4w4madt-perm-xsr-x-x | 15 | 1500 | 764 | 1.24e+03 | 61.6 % |
| v4w4madu-perm-addc-x-x | 15 | 1500 | 732 | 320 | 229 % |
| v4w4madu-perm-addc-x-x-i | 15 | 1500 | 904 | 1.28e+03 | 70.6 % |
| v4w4madu-perm-addsl-addsl-x | 15 | 1500 | 1439 | 3.84e+04 | 3.74 % |
| v4w4madu-perm-flip-x-x | 15 | 1445 | 745 | 1.02e+04 | 7.28 % |
| v4w4madu-perm-flip-x-x-i | 15 | 1429 | 418 | 4.1e+04 | 1.02 % |
| v4w4madu-perm-remad-x-x | 15 | 1500 | 760 | 1.24e+03 | 61.3 % |
| v4w4madu-perm-rot-x-x | 15 | 1500 | 762 | 1.24e+03 | 61.5 % |
| v4w4madu-perm-xors-x-x | 15 | 1500 | 785 | 1.28e+03 | 61.3 % |
| v4w4madu-perm-xors-x-x-i | 15 | 1500 | 1189 | 5.12e+03 | 23.2 % |
| v4w4madu-perm-xsl-x-x | 15 | 1500 | 761 | 1.24e+03 | 61.4 % |
| v4w4madu-perm-xsr-x-x | 15 | 1500 | 758 | 1.24e+03 | 61.1 % |
| v4w4rot-perm-addc-x-x | 15 | 1500 | 1331 | 9.92e+03 | 13.4 % |
| v4w4rot-perm-addc-x-x-i | 15 | 1500 | 1451 | 3.97e+04 | 3.66 % |
| v4w4rot-perm-addsl-addsl-x | 15 | 1500 | 1499 | 1.19e+06 | 0.126 % |
| v4w4rot-perm-flip-x-x | 15 | 1428 | 1313 | 3.17e+05 | 0.414 % |
| v4w4rot-perm-flip-x-x-i | 15 | 1430 | 839 | 1.27e+06 | 0.0661 % |
| v4w4rot-perm-remad-x-x | 15 | 1500 | 1447 | 3.84e+04 | 3.76 % |
| v4w4rot-perm-rot-x-x | 15 | 1500 | 1451 | 3.84e+04 | 3.77 % |
| v4w4rot-perm-xors-x-x | 15 | 1500 | 1437 | 3.97e+04 | 3.62 % |
| v4w4rot-perm-xors-x-x-i | 15 | 1500 | 1484 | 1.59e+05 | 0.935 % |
| v4w4rot-perm-xsl-x-x | 15 | 1500 | 1440 | 3.84e+04 | 3.75 % |
| v4w4rot-perm-xsr-x-x | 15 | 1500 | 1435 | 3.84e+04 | 3.73 % |

## Stage-A predictor (ridge on stage-A metrics; fitted on half the calibration rows, judged on the other half)

| K | rows | R² (test half) | Spearman (test half) | share of the test half's top 5 % kept by the predictor's top 50 % |
|---|---|---|---|---|
| 2 | 10584 | 0.899 | 0.917 | 0.98 |
| 4 | 10584 | 0.930 | 0.944 | 0.98 |

## B0 screen (seed 555 tiles 0..63, K [2, 4], best of a 3-point scale parabola; paired dK vs mad, SE ~0.004 bit at 64 tiles)

| structure | screened (spec x K) | best dK K2 | best dK K4 | share with dK > 0 |
|---|---|---|---|---|
| v=2-bs-addc-addc-addsl | 46 | -0.0536 | -0.3478 | 0.00 |
| v=2-bs-addc-addc-addsl-i | 50 | -0.0201 | -0.1665 | 0.00 |
| v=2-bs-addc-addc-x | 54 | -0.0433 | -0.1907 | 0.00 |
| v=2-bs-addc-addc-x-i | 56 | -0.0539 | -0.2895 | 0.00 |
| v=2-bs-addc-addsl-addc | 48 | -0.0219 | -0.1400 | 0.00 |
| v=2-bs-addc-addsl-addc-i | 48 | -0.0260 | -0.2008 | 0.00 |
| v=2-bs-addc-addsl-addsl | 54 | -0.0478 | -0.2655 | 0.00 |
| v=2-bs-addc-addsl-addsl-i | 58 | -0.0393 | -0.2033 | 0.00 |
| v=2-bs-addc-addsl-flip | 48 | -0.0279 | -0.1616 | 0.00 |
| v=2-bs-addc-addsl-flip-i | 48 | -0.0169 | -0.1431 | 0.00 |
| v=2-bs-addc-addsl-remad | 48 | -0.0538 | -0.2714 | 0.00 |
| v=2-bs-addc-addsl-remad-i | 50 | -0.0176 | -0.1652 | 0.00 |
| v=2-bs-addc-addsl-rot | 54 | -0.0205 | -0.2183 | 0.00 |
| v=2-bs-addc-addsl-rot-i | 56 | -0.0171 | -0.1826 | 0.00 |
| v=2-bs-addc-addsl-x | 62 | -0.0293 | -0.2552 | 0.00 |
| v=2-bs-addc-addsl-x-i | 72 | -0.0245 | -0.2848 | 0.00 |
| v=2-bs-addc-addsl-xors | 46 | -0.0427 | -0.2587 | 0.00 |
| v=2-bs-addc-addsl-xors-i | 54 | -0.0198 | -0.1443 | 0.00 |
| v=2-bs-addc-addsl-xsl | 48 | -0.0525 | -0.3836 | 0.00 |
| v=2-bs-addc-addsl-xsl-i | 58 | -0.0252 | -0.1577 | 0.00 |
| v=2-bs-addc-addsl-xsr | 56 | -0.0204 | -0.1615 | 0.00 |
| v=2-bs-addc-addsl-xsr-i | 50 | -0.0460 | -0.2985 | 0.00 |
| v=2-bs-addc-flip-addsl | 52 | -0.0569 | -0.2970 | 0.00 |
| v=2-bs-addc-flip-addsl-i | 56 | -0.0230 | -0.1613 | 0.00 |
| v=2-bs-addc-flip-x | 52 | -0.0785 | -0.3819 | 0.00 |
| v=2-bs-addc-flip-x-i | 48 | -0.0364 | -0.2288 | 0.00 |
| v=2-bs-addc-remad-addsl | 46 | -0.0525 | -0.3744 | 0.00 |
| v=2-bs-addc-remad-addsl-i | 54 | -0.0302 | -0.2113 | 0.00 |
| v=2-bs-addc-remad-x | 52 | -0.0386 | -0.2462 | 0.00 |
| v=2-bs-addc-remad-x-i | 50 | -0.0285 | -0.3067 | 0.00 |
| v=2-bs-addc-rot-addsl | 46 | -0.0213 | -0.1566 | 0.00 |
| v=2-bs-addc-rot-addsl-i | 50 | -0.0183 | -0.1684 | 0.00 |
| v=2-bs-addc-rot-x | 46 | -0.0263 | -0.2007 | 0.00 |
| v=2-bs-addc-rot-x-i | 50 | -0.0148 | -0.1408 | 0.00 |
| v=2-bs-addc-x-x | 132 | -0.0524 | -0.2998 | 0.00 |
| v=2-bs-addc-x-x-i | 98 | -0.0624 | -0.3470 | 0.00 |
| v=2-bs-addc-xors-addsl | 52 | -0.0660 | -0.4383 | 0.00 |
| v=2-bs-addc-xors-addsl-i | 48 | -0.0197 | -0.1400 | 0.00 |
| v=2-bs-addc-xors-x | 50 | -0.0288 | -0.1669 | 0.00 |
| v=2-bs-addc-xors-x-i | 50 | -0.0413 | -0.2104 | 0.00 |
| v=2-bs-addc-xsl-addsl | 50 | -0.0515 | -0.2974 | 0.00 |
| v=2-bs-addc-xsl-addsl-i | 48 | -0.0200 | -0.1411 | 0.00 |
| v=2-bs-addc-xsl-x | 46 | -0.0348 | -0.2392 | 0.00 |
| v=2-bs-addc-xsl-x-i | 56 | -0.0586 | -0.2491 | 0.00 |
| v=2-bs-addc-xsr-addsl | 52 | -0.0206 | -0.1401 | 0.00 |
| v=2-bs-addc-xsr-addsl-i | 48 | -0.0209 | -0.1605 | 0.00 |
| v=2-bs-addc-xsr-x | 62 | -0.0329 | -0.2121 | 0.00 |
| v=2-bs-addc-xsr-x-i | 48 | -0.0524 | -0.3316 | 0.00 |
| v=2-bs-addsl-addc-addc | 52 | -0.0585 | -0.2173 | 0.00 |
| v=2-bs-addsl-addc-addc-i | 54 | -0.0701 | -0.4499 | 0.00 |
| v=2-bs-addsl-addc-addsl | 56 | -0.0342 | -0.2111 | 0.00 |
| v=2-bs-addsl-addc-addsl-i | 46 | -0.0625 | -0.2707 | 0.00 |
| v=2-bs-addsl-addc-flip | 52 | -0.1183 | -0.4578 | 0.00 |
| v=2-bs-addsl-addc-flip-i | 48 | -0.0178 | -0.1498 | 0.00 |
| v=2-bs-addsl-addc-remad | 54 | -0.0350 | -0.2203 | 0.00 |
| v=2-bs-addsl-addc-remad-i | 52 | -0.0183 | -0.1671 | 0.00 |
| v=2-bs-addsl-addc-rot | 48 | -0.0435 | -0.2831 | 0.00 |
| v=2-bs-addsl-addc-rot-i | 50 | -0.0470 | -0.2538 | 0.00 |
| v=2-bs-addsl-addc-x | 66 | -0.0412 | -0.1995 | 0.00 |
| v=2-bs-addsl-addc-x-i | 164 | -0.0601 | -0.3029 | 0.00 |
| v=2-bs-addsl-addc-xors | 50 | -0.0406 | -0.2053 | 0.00 |
| v=2-bs-addsl-addc-xors-i | 56 | -0.0482 | -0.2110 | 0.00 |
| v=2-bs-addsl-addc-xsl | 46 | -0.0617 | -0.3953 | 0.00 |
| v=2-bs-addsl-addc-xsl-i | 52 | -0.0464 | -0.2149 | 0.00 |
| v=2-bs-addsl-addc-xsr | 46 | -0.0587 | -0.3024 | 0.00 |
| v=2-bs-addsl-addc-xsr-i | 62 | -0.0210 | -0.1526 | 0.00 |
| v=2-bs-addsl-addsl-addc | 56 | -0.0531 | -0.2903 | 0.00 |
| v=2-bs-addsl-addsl-addc-i | 96 | -0.0236 | -0.2736 | 0.00 |
| v=2-bs-addsl-addsl-addsl | 62 | -0.0393 | -0.1913 | 0.00 |
| v=2-bs-addsl-addsl-flip | 50 | -0.0187 | -0.1809 | 0.00 |
| v=2-bs-addsl-addsl-flip-i | 50 | -0.0628 | -0.2772 | 0.00 |
| v=2-bs-addsl-addsl-remad | 56 | -0.0263 | -0.2226 | 0.00 |
| v=2-bs-addsl-addsl-rot | 48 | -0.0419 | -0.2450 | 0.00 |
| v=2-bs-addsl-addsl-x | 134 | -0.0393 | -0.2626 | 0.00 |
| v=2-bs-addsl-addsl-xors | 54 | -0.0281 | -0.1736 | 0.00 |
| v=2-bs-addsl-addsl-xors-i | 50 | -0.0794 | -0.4624 | 0.00 |
| v=2-bs-addsl-addsl-xsl | 50 | -0.0280 | -0.1558 | 0.00 |
| v=2-bs-addsl-addsl-xsr | 56 | -0.0185 | -0.1897 | 0.00 |
| v=2-bs-addsl-flip-addc | 48 | -0.0345 | -0.2741 | 0.00 |
| v=2-bs-addsl-flip-addc-i | 48 | -0.0238 | -0.1994 | 0.00 |
| v=2-bs-addsl-flip-addsl | 50 | -0.0437 | -0.2725 | 0.00 |
| v=2-bs-addsl-flip-addsl-i | 48 | -0.0850 | -0.3282 | 0.00 |
| v=2-bs-addsl-flip-flip | 48 | -0.0685 | -0.3187 | 0.00 |
| v=2-bs-addsl-flip-flip-i | 46 | -0.1140 | -0.4484 | 0.00 |
| v=2-bs-addsl-flip-remad | 54 | -0.0245 | -0.1652 | 0.00 |
| v=2-bs-addsl-flip-remad-i | 58 | -0.0225 | -0.1669 | 0.00 |
| v=2-bs-addsl-flip-rot | 50 | -0.0245 | -0.2329 | 0.00 |
| v=2-bs-addsl-flip-rot-i | 52 | -0.0680 | -0.3144 | 0.00 |
| v=2-bs-addsl-flip-x | 52 | -0.0494 | -0.1675 | 0.00 |
| v=2-bs-addsl-flip-x-i | 54 | -0.0355 | -0.2192 | 0.00 |
| v=2-bs-addsl-flip-xors | 46 | -0.0390 | -0.2042 | 0.00 |
| v=2-bs-addsl-flip-xors-i | 48 | -0.0769 | -0.3846 | 0.00 |
| v=2-bs-addsl-flip-xsl | 48 | -0.0374 | -0.2980 | 0.00 |
| v=2-bs-addsl-flip-xsl-i | 46 | -0.0315 | -0.1839 | 0.00 |
| v=2-bs-addsl-flip-xsr | 46 | -0.0222 | -0.3210 | 0.00 |
| v=2-bs-addsl-flip-xsr-i | 48 | -0.0394 | -0.2052 | 0.00 |
| v=2-bs-addsl-remad-addc | 50 | -0.0208 | -0.1968 | 0.00 |
| v=2-bs-addsl-remad-addc-i | 76 | -0.0441 | -0.3183 | 0.00 |
| v=2-bs-addsl-remad-addsl | 60 | -0.0153 | -0.1301 | 0.00 |
| v=2-bs-addsl-remad-flip | 48 | -0.0287 | -0.1776 | 0.00 |
| v=2-bs-addsl-remad-flip-i | 52 | -0.0541 | -0.2922 | 0.00 |
| v=2-bs-addsl-remad-remad | 46 | -0.0210 | -0.1685 | 0.00 |
| v=2-bs-addsl-remad-rot | 54 | -0.0196 | -0.1587 | 0.00 |
| v=2-bs-addsl-remad-x | 66 | -0.0246 | -0.2000 | 0.00 |
| v=2-bs-addsl-remad-xors | 46 | -0.0166 | -0.1381 | 0.00 |
| v=2-bs-addsl-remad-xors-i | 56 | -0.0560 | -0.3052 | 0.00 |
| v=2-bs-addsl-remad-xsl | 46 | -0.0212 | -0.1435 | 0.00 |
| v=2-bs-addsl-remad-xsr | 46 | -0.0410 | -0.2586 | 0.00 |
| v=2-bs-addsl-rot-addc | 46 | -0.0404 | -0.2173 | 0.00 |
| v=2-bs-addsl-rot-addc-i | 52 | -0.0206 | -0.1499 | 0.00 |
| v=2-bs-addsl-rot-addsl | 50 | -0.0236 | -0.1714 | 0.00 |
| v=2-bs-addsl-rot-flip | 48 | -0.0201 | -0.1457 | 0.00 |
| v=2-bs-addsl-rot-flip-i | 52 | -0.0225 | -0.1520 | 0.00 |
| v=2-bs-addsl-rot-remad | 44 | -0.0439 | -0.2265 | 0.00 |
| v=2-bs-addsl-rot-rot | 46 | -0.0400 | -0.2314 | 0.00 |
| v=2-bs-addsl-rot-x | 52 | -0.0215 | -0.1617 | 0.00 |
| v=2-bs-addsl-rot-xors | 46 | -0.0145 | -0.1538 | 0.00 |
| v=2-bs-addsl-rot-xors-i | 46 | -0.0527 | -0.3335 | 0.00 |
| v=2-bs-addsl-rot-xsl | 50 | -0.0395 | -0.2544 | 0.00 |
| v=2-bs-addsl-rot-xsr | 54 | -0.0281 | -0.2006 | 0.00 |
| v=2-bs-addsl-x-x | 970 | -0.0185 | -0.1415 | 0.00 |
| v=2-bs-addsl-xors-addc | 48 | -0.0608 | -0.3816 | 0.00 |
| v=2-bs-addsl-xors-addc-i | 60 | -0.0222 | -0.1504 | 0.00 |
| v=2-bs-addsl-xors-addsl | 52 | -0.0326 | -0.2310 | 0.00 |
| v=2-bs-addsl-xors-addsl-i | 54 | -0.0598 | -0.2873 | 0.00 |
| v=2-bs-addsl-xors-flip | 56 | -0.0230 | -0.2075 | 0.00 |
| v=2-bs-addsl-xors-flip-i | 44 | -0.0632 | -0.4700 | 0.00 |
| v=2-bs-addsl-xors-remad | 48 | -0.0479 | -0.2805 | 0.00 |
| v=2-bs-addsl-xors-remad-i | 56 | -0.0392 | -0.2137 | 0.00 |
| v=2-bs-addsl-xors-rot | 50 | -0.0187 | -0.1479 | 0.00 |
| v=2-bs-addsl-xors-rot-i | 48 | -0.0323 | -0.2682 | 0.00 |
| v=2-bs-addsl-xors-x | 60 | -0.0322 | -0.2466 | 0.00 |
| v=2-bs-addsl-xors-x-i | 68 | -0.0510 | -0.2607 | 0.00 |
| v=2-bs-addsl-xors-xors | 44 | -0.0305 | -0.2031 | 0.00 |
| v=2-bs-addsl-xors-xors-i | 52 | -0.0454 | -0.2983 | 0.00 |
| v=2-bs-addsl-xors-xsl | 46 | -0.0241 | -0.1677 | 0.00 |
| v=2-bs-addsl-xors-xsl-i | 48 | -0.0404 | -0.1603 | 0.00 |
| v=2-bs-addsl-xors-xsr | 44 | -0.0249 | -0.3731 | 0.00 |
| v=2-bs-addsl-xors-xsr-i | 48 | -0.0430 | -0.2525 | 0.00 |
| v=2-bs-addsl-xsl-addc | 48 | -0.0261 | -0.1589 | 0.00 |
| v=2-bs-addsl-xsl-addc-i | 50 | -0.0236 | -0.1598 | 0.00 |
| v=2-bs-addsl-xsl-addsl | 46 | -0.0292 | -0.1889 | 0.00 |
| v=2-bs-addsl-xsl-flip | 50 | -0.0517 | -0.2921 | 0.00 |
| v=2-bs-addsl-xsl-flip-i | 48 | -0.0274 | -0.1685 | 0.00 |
| v=2-bs-addsl-xsl-remad | 46 | -0.0270 | -0.2388 | 0.00 |
| v=2-bs-addsl-xsl-rot | 48 | -0.0215 | -0.1942 | 0.00 |
| v=2-bs-addsl-xsl-x | 44 | -0.0265 | -0.1713 | 0.00 |
| v=2-bs-addsl-xsl-xors | 46 | -0.0271 | -0.1674 | 0.00 |
| v=2-bs-addsl-xsl-xors-i | 50 | -0.0375 | -0.1752 | 0.00 |
| v=2-bs-addsl-xsl-xsl | 46 | -0.0284 | -0.1562 | 0.00 |
| v=2-bs-addsl-xsl-xsr | 48 | -0.0247 | -0.1588 | 0.00 |
| v=2-bs-addsl-xsr-addc | 50 | -0.0239 | -0.1717 | 0.00 |
| v=2-bs-addsl-xsr-addc-i | 70 | -0.0601 | -0.2951 | 0.00 |
| v=2-bs-addsl-xsr-addsl | 50 | -0.0297 | -0.2075 | 0.00 |
| v=2-bs-addsl-xsr-flip | 54 | -0.0251 | -0.1561 | 0.00 |
| v=2-bs-addsl-xsr-flip-i | 44 | -0.0378 | -0.2167 | 0.00 |
| v=2-bs-addsl-xsr-remad | 48 | -0.0424 | -0.2307 | 0.00 |
| v=2-bs-addsl-xsr-rot | 48 | -0.0252 | -0.1595 | 0.00 |
| v=2-bs-addsl-xsr-x | 84 | -0.0174 | -0.1943 | 0.00 |
| v=2-bs-addsl-xsr-xors | 52 | -0.0310 | -0.2669 | 0.00 |
| v=2-bs-addsl-xsr-xors-i | 46 | -0.1028 | -0.4663 | 0.00 |
| v=2-bs-addsl-xsr-xsl | 52 | -0.0184 | -0.1474 | 0.00 |
| v=2-bs-addsl-xsr-xsr | 48 | -0.0222 | -0.1680 | 0.00 |
| v=2-bs-flip-addc-addsl | 48 | -0.0991 | -0.4454 | 0.00 |
| v=2-bs-flip-addc-addsl-i | 46 | -0.0387 | -0.2400 | 0.00 |
| v=2-bs-flip-addc-x | 48 | -0.0450 | -0.2442 | 0.00 |
| v=2-bs-flip-addc-x-i | 44 | -0.0749 | -0.3668 | 0.00 |
| v=2-bs-flip-addsl-addc | 48 | -0.0690 | -0.4620 | 0.00 |
| v=2-bs-flip-addsl-addc-i | 46 | -0.0614 | -0.2805 | 0.00 |
| v=2-bs-flip-addsl-addsl | 46 | -0.0452 | -0.2581 | 0.00 |
| v=2-bs-flip-addsl-addsl-i | 50 | -0.0424 | -0.1909 | 0.00 |
| v=2-bs-flip-addsl-flip | 46 | -0.0588 | -0.2078 | 0.00 |
| v=2-bs-flip-addsl-flip-i | 44 | -0.0685 | -0.4578 | 0.00 |
| v=2-bs-flip-addsl-remad | 56 | -0.0161 | -0.1456 | 0.00 |
| v=2-bs-flip-addsl-remad-i | 52 | -0.0251 | -0.1876 | 0.00 |
| v=2-bs-flip-addsl-rot | 54 | -0.0225 | -0.2076 | 0.00 |
| v=2-bs-flip-addsl-rot-i | 54 | -0.0427 | -0.2167 | 0.00 |
| v=2-bs-flip-addsl-x | 54 | -0.0701 | -0.4092 | 0.00 |
| v=2-bs-flip-addsl-x-i | 56 | -0.0495 | -0.2396 | 0.00 |
| v=2-bs-flip-addsl-xors | 50 | -0.0647 | -0.4180 | 0.00 |
| v=2-bs-flip-addsl-xors-i | 44 | -0.0434 | -0.2650 | 0.00 |
| v=2-bs-flip-addsl-xsl | 46 | -0.0481 | -0.2973 | 0.00 |
| v=2-bs-flip-addsl-xsl-i | 46 | -0.0322 | -0.2377 | 0.00 |
| v=2-bs-flip-addsl-xsr | 52 | -0.0208 | -0.1578 | 0.00 |
| v=2-bs-flip-addsl-xsr-i | 46 | -0.0459 | -0.2667 | 0.00 |
| v=2-bs-flip-flip-addsl | 46 | -0.0417 | -0.2265 | 0.00 |
| v=2-bs-flip-flip-addsl-i | 44 | -0.0496 | -0.3138 | 0.00 |
| v=2-bs-flip-flip-x | 48 | -0.0718 | -0.3736 | 0.00 |
| v=2-bs-flip-flip-x-i | 46 | -0.0472 | -0.2576 | 0.00 |
| v=2-bs-flip-remad-addsl | 50 | -0.0402 | -0.2206 | 0.00 |
| v=2-bs-flip-remad-addsl-i | 54 | -0.0516 | -0.2814 | 0.00 |
| v=2-bs-flip-remad-x | 52 | -0.0220 | -0.1672 | 0.00 |
| v=2-bs-flip-remad-x-i | 52 | -0.0246 | -0.2037 | 0.00 |
| v=2-bs-flip-rot-addsl | 44 | -0.0270 | -0.1586 | 0.00 |
| v=2-bs-flip-rot-addsl-i | 46 | -0.1281 | -0.4803 | 0.00 |
| v=2-bs-flip-rot-x | 46 | -0.0244 | -0.3045 | 0.00 |
| v=2-bs-flip-rot-x-i | 48 | -0.0269 | -0.2235 | 0.00 |
| v=2-bs-flip-x-x | 64 | -0.0650 | -0.3012 | 0.00 |
| v=2-bs-flip-x-x-i | 46 | -0.0476 | -0.2549 | 0.00 |
| v=2-bs-flip-xors-addsl | 48 | -0.0520 | -0.3366 | 0.00 |
| v=2-bs-flip-xors-addsl-i | 48 | -0.0643 | -0.3092 | 0.00 |
| v=2-bs-flip-xors-x | 52 | -0.0576 | -0.3131 | 0.00 |
| v=2-bs-flip-xors-x-i | 44 | -0.0217 | -0.1598 | 0.00 |
| v=2-bs-flip-xsl-addsl | 54 | -0.0274 | -0.2202 | 0.00 |
| v=2-bs-flip-xsl-addsl-i | 46 | -0.0292 | -0.2122 | 0.00 |
| v=2-bs-flip-xsl-x | 60 | -0.0235 | -0.2430 | 0.00 |
| v=2-bs-flip-xsl-x-i | 54 | -0.0342 | -0.2416 | 0.00 |
| v=2-bs-flip-xsr-addsl | 46 | -0.0185 | -0.1624 | 0.00 |
| v=2-bs-flip-xsr-addsl-i | 52 | -0.0572 | -0.2952 | 0.00 |
| v=2-bs-flip-xsr-x | 48 | -0.0439 | -0.3649 | 0.00 |
| v=2-bs-flip-xsr-x-i | 50 | -0.0267 | -0.1543 | 0.00 |
| v=2-bs-remad-addc-addsl | 50 | -0.0196 | -0.1637 | 0.00 |
| v=2-bs-remad-addc-addsl-i | 64 | -0.0185 | -0.1483 | 0.00 |
| v=2-bs-remad-addc-x | 50 | -0.0462 | -0.2098 | 0.00 |
| v=2-bs-remad-addc-x-i | 108 | -0.0418 | -0.2999 | 0.00 |
| v=2-bs-remad-addsl-addc | 48 | -0.0292 | -0.1623 | 0.00 |
| v=2-bs-remad-addsl-addc-i | 90 | -0.0458 | -0.2227 | 0.00 |
| v=2-bs-remad-addsl-addsl | 70 | -0.0218 | -0.2200 | 0.00 |
| v=2-bs-remad-addsl-flip | 48 | -0.0211 | -0.1574 | 0.00 |
| v=2-bs-remad-addsl-flip-i | 48 | -0.0229 | -0.1579 | 0.00 |
| v=2-bs-remad-addsl-remad | 44 | -0.0262 | -0.1696 | 0.00 |
| v=2-bs-remad-addsl-rot | 46 | -0.0239 | -0.2189 | 0.00 |
| v=2-bs-remad-addsl-x | 86 | -0.0206 | -0.2988 | 0.00 |
| v=2-bs-remad-addsl-xors | 50 | -0.0268 | -0.2048 | 0.00 |
| v=2-bs-remad-addsl-xors-i | 56 | -0.0684 | -0.3350 | 0.00 |
| v=2-bs-remad-addsl-xsl | 50 | -0.0215 | -0.1430 | 0.00 |
| v=2-bs-remad-addsl-xsr | 50 | -0.0198 | -0.1768 | 0.00 |
| v=2-bs-remad-flip-addsl | 50 | -0.0229 | -0.2115 | 0.00 |
| v=2-bs-remad-flip-addsl-i | 46 | -0.0314 | -0.1963 | 0.00 |
| v=2-bs-remad-flip-x | 50 | -0.0576 | -0.2933 | 0.00 |
| v=2-bs-remad-flip-x-i | 48 | -0.0171 | -0.1516 | 0.00 |
| v=2-bs-remad-remad-addsl | 54 | -0.0190 | -0.1687 | 0.00 |
| v=2-bs-remad-remad-x | 56 | -0.0474 | -0.2743 | 0.00 |
| v=2-bs-remad-rot-addsl | 48 | -0.0212 | -0.1698 | 0.00 |
| v=2-bs-remad-rot-x | 46 | -0.0420 | -0.2090 | 0.00 |
| v=2-bs-remad-x-x | 316 | -0.0227 | -0.1929 | 0.00 |
| v=2-bs-remad-xors-addsl | 48 | -0.0231 | -0.1447 | 0.00 |
| v=2-bs-remad-xors-addsl-i | 54 | -0.0162 | -0.1547 | 0.00 |
| v=2-bs-remad-xors-x | 62 | -0.0208 | -0.1651 | 0.00 |
| v=2-bs-remad-xors-x-i | 64 | -0.0255 | -0.1886 | 0.00 |
| v=2-bs-remad-xsl-addsl | 54 | -0.0189 | -0.1795 | 0.00 |
| v=2-bs-remad-xsl-x | 52 | -0.0291 | -0.2162 | 0.00 |
| v=2-bs-remad-xsr-addsl | 46 | -0.0408 | -0.2498 | 0.00 |
| v=2-bs-remad-xsr-x | 60 | -0.0455 | -0.2177 | 0.00 |
| v=2-bs-rot-addc-addsl | 46 | -0.0385 | -0.2235 | 0.00 |
| v=2-bs-rot-addc-addsl-i | 50 | -0.0256 | -0.1486 | 0.00 |
| v=2-bs-rot-addc-x | 54 | -0.0209 | -0.1713 | 0.00 |
| v=2-bs-rot-addc-x-i | 90 | -0.0198 | -0.2944 | 0.00 |
| v=2-bs-rot-addsl-addc | 46 | -0.0383 | -0.2942 | 0.00 |
| v=2-bs-rot-addsl-addc-i | 48 | -0.0231 | -0.2982 | 0.00 |
| v=2-bs-rot-addsl-addsl | 46 | -0.0239 | -0.2075 | 0.00 |
| v=2-bs-rot-addsl-flip | 46 | -0.0418 | -0.2232 | 0.00 |
| v=2-bs-rot-addsl-flip-i | 46 | -0.0204 | -0.1463 | 0.00 |
| v=2-bs-rot-addsl-remad | 44 | -0.0232 | -0.1961 | 0.00 |
| v=2-bs-rot-addsl-rot | 46 | -0.0195 | -0.1470 | 0.00 |
| v=2-bs-rot-addsl-x | 62 | -0.0184 | -0.1448 | 0.00 |
| v=2-bs-rot-addsl-xors | 50 | -0.0212 | -0.1522 | 0.00 |
| v=2-bs-rot-addsl-xors-i | 44 | -0.0295 | -0.1585 | 0.00 |
| v=2-bs-rot-addsl-xsl | 50 | -0.0284 | -0.1973 | 0.00 |
| v=2-bs-rot-addsl-xsr | 46 | -0.0416 | -0.2177 | 0.00 |
| v=2-bs-rot-flip-addsl | 48 | -0.0213 | -0.1469 | 0.00 |
| v=2-bs-rot-flip-addsl-i | 44 | -0.0235 | -0.2054 | 0.00 |
| v=2-bs-rot-flip-x | 48 | -0.0210 | -0.1424 | 0.00 |
| v=2-bs-rot-flip-x-i | 46 | -0.0260 | -0.2177 | 0.00 |
| v=2-bs-rot-remad-addsl | 54 | -0.0265 | -0.2021 | 0.00 |
| v=2-bs-rot-remad-x | 46 | -0.0312 | -0.2159 | 0.00 |
| v=2-bs-rot-rot-addsl | 48 | -0.0302 | -0.2111 | 0.00 |
| v=2-bs-rot-rot-x | 52 | -0.0200 | -0.1408 | 0.00 |
| v=2-bs-rot-x-x | 548 | -0.0159 | -0.1421 | 0.00 |
| v=2-bs-rot-xors-addsl | 46 | -0.0375 | -0.2138 | 0.00 |
| v=2-bs-rot-xors-addsl-i | 50 | -0.0331 | -0.1712 | 0.00 |
| v=2-bs-rot-xors-x | 50 | -0.0279 | -0.2119 | 0.00 |
| v=2-bs-rot-xors-x-i | 56 | -0.0182 | -0.1582 | 0.00 |
| v=2-bs-rot-xsl-addsl | 48 | -0.0277 | -0.2022 | 0.00 |
| v=2-bs-rot-xsl-x | 46 | -0.0179 | -0.1554 | 0.00 |
| v=2-bs-rot-xsr-addsl | 52 | -0.0256 | -0.2247 | 0.00 |
| v=2-bs-rot-xsr-x | 50 | -0.0301 | -0.2471 | 0.00 |
| v=2-bs-x-x-x | 1432 | -0.0405 | -0.1792 | 0.00 |
| v=2-bs-xors-addc-addsl | 50 | -0.0339 | -0.1970 | 0.00 |
| v=2-bs-xors-addc-addsl-i | 46 | -0.0219 | -0.1492 | 0.00 |
| v=2-bs-xors-addc-x | 50 | -0.0548 | -0.2215 | 0.00 |
| v=2-bs-xors-addc-x-i | 50 | -0.1144 | -0.4437 | 0.00 |
| v=2-bs-xors-addsl-addc | 48 | -0.0299 | -0.1718 | 0.00 |
| v=2-bs-xors-addsl-addc-i | 54 | -0.0201 | -0.1841 | 0.00 |
| v=2-bs-xors-addsl-addsl | 52 | -0.0278 | -0.1965 | 0.00 |
| v=2-bs-xors-addsl-addsl-i | 56 | -0.1208 | -0.4552 | 0.00 |
| v=2-bs-xors-addsl-flip | 50 | -0.0386 | -0.1990 | 0.00 |
| v=2-bs-xors-addsl-flip-i | 46 | -0.1210 | -0.4548 | 0.00 |
| v=2-bs-xors-addsl-remad | 48 | -0.0288 | -0.3383 | 0.00 |
| v=2-bs-xors-addsl-remad-i | 54 | -0.0415 | -0.2395 | 0.00 |
| v=2-bs-xors-addsl-rot | 48 | -0.0268 | -0.1785 | 0.00 |
| v=2-bs-xors-addsl-rot-i | 48 | -0.0518 | -0.2993 | 0.00 |
| v=2-bs-xors-addsl-x | 56 | -0.0319 | -0.1819 | 0.00 |
| v=2-bs-xors-addsl-x-i | 62 | -0.0643 | -0.3488 | 0.00 |
| v=2-bs-xors-addsl-xors | 48 | -0.0324 | -0.2097 | 0.00 |
| v=2-bs-xors-addsl-xors-i | 50 | -0.0624 | -0.3341 | 0.00 |
| v=2-bs-xors-addsl-xsl | 46 | -0.0257 | -0.1482 | 0.00 |
| v=2-bs-xors-addsl-xsl-i | 50 | -0.1162 | -0.4544 | 0.00 |
| v=2-bs-xors-addsl-xsr | 50 | -0.0282 | -0.2106 | 0.00 |
| v=2-bs-xors-addsl-xsr-i | 54 | -0.0454 | -0.3242 | 0.00 |
| v=2-bs-xors-flip-addsl | 52 | -0.0241 | -0.2547 | 0.00 |
| v=2-bs-xors-flip-addsl-i | 46 | -0.0737 | -0.3980 | 0.00 |
| v=2-bs-xors-flip-x | 48 | -0.0372 | -0.2813 | 0.00 |
| v=2-bs-xors-flip-x-i | 48 | -0.0713 | -0.3123 | 0.00 |
| v=2-bs-xors-remad-addsl | 50 | -0.0286 | -0.1975 | 0.00 |
| v=2-bs-xors-remad-addsl-i | 46 | -0.0437 | -0.2512 | 0.00 |
| v=2-bs-xors-remad-x | 46 | -0.0275 | -0.1724 | 0.00 |
| v=2-bs-xors-remad-x-i | 60 | -0.0208 | -0.1430 | 0.00 |
| v=2-bs-xors-rot-addsl | 52 | -0.0234 | -0.2176 | 0.00 |
| v=2-bs-xors-rot-addsl-i | 58 | -0.0211 | -0.1645 | 0.00 |
| v=2-bs-xors-rot-x | 46 | -0.0249 | -0.1764 | 0.00 |
| v=2-bs-xors-rot-x-i | 56 | -0.0318 | -0.1666 | 0.00 |
| v=2-bs-xors-x-x | 92 | -0.0574 | -0.2962 | 0.00 |
| v=2-bs-xors-x-x-i | 70 | -0.1249 | -0.4385 | 0.00 |
| v=2-bs-xors-xors-addsl | 52 | -0.0281 | -0.1554 | 0.00 |
| v=2-bs-xors-xors-addsl-i | 50 | -0.0690 | -0.3488 | 0.00 |
| v=2-bs-xors-xors-x | 50 | -0.0394 | -0.2425 | 0.00 |
| v=2-bs-xors-xors-x-i | 58 | -0.1199 | -0.4624 | 0.00 |
| v=2-bs-xors-xsl-addsl | 46 | -0.0310 | -0.2058 | 0.00 |
| v=2-bs-xors-xsl-addsl-i | 48 | -0.0666 | -0.3198 | 0.00 |
| v=2-bs-xors-xsl-x | 46 | -0.0654 | -0.3498 | 0.00 |
| v=2-bs-xors-xsl-x-i | 54 | -0.0399 | -0.2343 | 0.00 |
| v=2-bs-xors-xsr-addsl | 48 | -0.0263 | -0.2126 | 0.00 |
| v=2-bs-xors-xsr-addsl-i | 54 | -0.0224 | -0.1408 | 0.00 |
| v=2-bs-xors-xsr-x | 52 | -0.0412 | -0.2317 | 0.00 |
| v=2-bs-xors-xsr-x-i | 56 | -0.0919 | -0.4534 | 0.00 |
| v=2-bs-xsl-addc-addsl | 44 | -0.0280 | -0.2267 | 0.00 |
| v=2-bs-xsl-addc-addsl-i | 48 | -0.0406 | -0.2044 | 0.00 |
| v=2-bs-xsl-addc-x | 44 | -0.0440 | -0.3019 | 0.00 |
| v=2-bs-xsl-addc-x-i | 68 | -0.0297 | -0.1511 | 0.00 |
| v=2-bs-xsl-addsl-addc | 46 | -0.0617 | -0.3520 | 0.00 |
| v=2-bs-xsl-addsl-addc-i | 54 | -0.0180 | -0.1402 | 0.00 |
| v=2-bs-xsl-addsl-addsl | 48 | -0.0511 | -0.2168 | 0.00 |
| v=2-bs-xsl-addsl-flip | 52 | -0.0298 | -0.2095 | 0.00 |
| v=2-bs-xsl-addsl-flip-i | 46 | -0.0290 | -0.2024 | 0.00 |
| v=2-bs-xsl-addsl-remad | 48 | -0.0267 | -0.2144 | 0.00 |
| v=2-bs-xsl-addsl-rot | 52 | -0.0285 | -0.2026 | 0.00 |
| v=2-bs-xsl-addsl-x | 50 | -0.0283 | -0.1792 | 0.00 |
| v=2-bs-xsl-addsl-xors | 50 | -0.0453 | -0.2770 | 0.00 |
| v=2-bs-xsl-addsl-xors-i | 46 | -0.0687 | -0.3122 | 0.00 |
| v=2-bs-xsl-addsl-xsl | 48 | -0.0452 | -0.2291 | 0.00 |
| v=2-bs-xsl-addsl-xsr | 50 | -0.0414 | -0.2244 | 0.00 |
| v=2-bs-xsl-flip-addsl | 48 | -0.0296 | -0.1839 | 0.00 |
| v=2-bs-xsl-flip-addsl-i | 46 | -0.0273 | -0.1977 | 0.00 |
| v=2-bs-xsl-flip-x | 48 | -0.0281 | -0.3201 | 0.00 |
| v=2-bs-xsl-flip-x-i | 54 | -0.0454 | -0.2573 | 0.00 |
| v=2-bs-xsl-remad-addsl | 48 | -0.0259 | -0.2044 | 0.00 |
| v=2-bs-xsl-remad-x | 46 | -0.0245 | -0.1981 | 0.00 |
| v=2-bs-xsl-rot-addsl | 48 | -0.0445 | -0.2436 | 0.00 |
| v=2-bs-xsl-rot-x | 48 | -0.0252 | -0.2004 | 0.00 |
| v=2-bs-xsl-x-x | 58 | -0.0607 | -0.3407 | 0.00 |
| v=2-bs-xsl-xors-addsl | 46 | -0.0458 | -0.2227 | 0.00 |
| v=2-bs-xsl-xors-addsl-i | 50 | -0.0641 | -0.3715 | 0.00 |
| v=2-bs-xsl-xors-x | 50 | -0.0310 | -0.2535 | 0.00 |
| v=2-bs-xsl-xors-x-i | 48 | -0.1192 | -0.4506 | 0.00 |
| v=2-bs-xsl-xsl-addsl | 48 | -0.0433 | -0.2409 | 0.00 |
| v=2-bs-xsl-xsl-x | 48 | -0.0242 | -0.1471 | 0.00 |
| v=2-bs-xsl-xsr-addsl | 48 | -0.0276 | -0.1987 | 0.00 |
| v=2-bs-xsl-xsr-x | 50 | -0.0366 | -0.2202 | 0.00 |
| v=2-bs-xsr-addc-addsl | 54 | -0.0271 | -0.1975 | 0.00 |
| v=2-bs-xsr-addc-addsl-i | 50 | -0.0454 | -0.2790 | 0.00 |
| v=2-bs-xsr-addc-x | 52 | -0.0390 | -0.2202 | 0.00 |
| v=2-bs-xsr-addc-x-i | 48 | -0.0671 | -0.3282 | 0.00 |
| v=2-bs-xsr-addsl-addc | 54 | -0.0193 | -0.1600 | 0.00 |
| v=2-bs-xsr-addsl-addc-i | 56 | -0.0306 | -0.4354 | 0.00 |
| v=2-bs-xsr-addsl-addsl | 46 | -0.0197 | -0.1349 | 0.00 |
| v=2-bs-xsr-addsl-flip | 50 | -0.0451 | -0.2685 | 0.00 |
| v=2-bs-xsr-addsl-flip-i | 44 | -0.0427 | -0.2315 | 0.00 |
| v=2-bs-xsr-addsl-remad | 48 | -0.0193 | -0.1654 | 0.00 |
| v=2-bs-xsr-addsl-rot | 46 | -0.0267 | -0.1995 | 0.00 |
| v=2-bs-xsr-addsl-x | 66 | -0.0216 | -0.2099 | 0.00 |
| v=2-bs-xsr-addsl-xors | 46 | -0.0301 | -0.2667 | 0.00 |
| v=2-bs-xsr-addsl-xors-i | 52 | -0.0315 | -0.2234 | 0.00 |
| v=2-bs-xsr-addsl-xsl | 44 | -0.0219 | -0.1683 | 0.00 |
| v=2-bs-xsr-addsl-xsr | 48 | -0.0277 | -0.2014 | 0.00 |
| v=2-bs-xsr-flip-addsl | 50 | -0.0279 | -0.2237 | 0.00 |
| v=2-bs-xsr-flip-addsl-i | 54 | -0.0257 | -0.2256 | 0.00 |
| v=2-bs-xsr-flip-x | 46 | -0.0601 | -0.3632 | 0.00 |
| v=2-bs-xsr-flip-x-i | 52 | -0.0262 | -0.2619 | 0.00 |
| v=2-bs-xsr-remad-addsl | 50 | -0.0182 | -0.1641 | 0.00 |
| v=2-bs-xsr-remad-x | 54 | -0.0478 | -0.2512 | 0.00 |
| v=2-bs-xsr-rot-addsl | 48 | -0.0453 | -0.2785 | 0.00 |
| v=2-bs-xsr-rot-x | 48 | -0.0551 | -0.3169 | 0.00 |
| v=2-bs-xsr-x-x | 166 | -0.0635 | -0.2816 | 0.00 |
| v=2-bs-xsr-xors-addsl | 48 | -0.0391 | -0.2497 | 0.00 |
| v=2-bs-xsr-xors-addsl-i | 52 | -0.1005 | -0.4592 | 0.00 |
| v=2-bs-xsr-xors-x | 50 | -0.0485 | -0.2823 | 0.00 |
| v=2-bs-xsr-xors-x-i | 48 | -0.0451 | -0.2637 | 0.00 |
| v=2-bs-xsr-xsl-addsl | 48 | -0.0372 | -0.2222 | 0.00 |
| v=2-bs-xsr-xsl-x | 50 | -0.0544 | -0.2932 | 0.00 |
| v=2-bs-xsr-xsr-addsl | 52 | -0.0447 | -0.3128 | 0.00 |
| v=2-bs-xsr-xsr-x | 50 | -0.0437 | -0.2901 | 0.00 |
| v=2-perm-addc-addc-x | 54 | -0.0161 | -0.3037 | 0.00 |
| v=2-perm-addc-addc-x-i | 66 | -0.0085 | -0.2680 | 0.00 |
| v=2-perm-addc-addsl-addsl | 54 | -0.0164 | -0.2998 | 0.00 |
| v=2-perm-addc-addsl-addsl-i | 52 | -0.0108 | -0.2650 | 0.00 |
| v=2-perm-addc-addsl-x | 84 | -0.0173 | -0.2568 | 0.00 |
| v=2-perm-addc-addsl-x-i | 102 | -0.0061 | -0.2642 | 0.00 |
| v=2-perm-addc-flip-x | 76 | -0.0023 | -0.2562 | 0.00 |
| v=2-perm-addc-flip-x-i | 52 | -0.0082 | -0.3163 | 0.00 |
| v=2-perm-addc-remad-x | 124 | +0.0008 | -0.2596 | 0.01 |
| v=2-perm-addc-remad-x-i | 130 | +0.0007 | -0.2724 | 0.01 |
| v=2-perm-addc-rot-x | 100 | -0.0032 | -0.2769 | 0.00 |
| v=2-perm-addc-rot-x-i | 108 | -0.0015 | -0.2495 | 0.00 |
| v=2-perm-addc-x-x | 126 | -0.0107 | -0.2573 | 0.00 |
| v=2-perm-addc-x-x-i | 192 | -0.0025 | -0.2710 | 0.00 |
| v=2-perm-addc-xors-x | 48 | -0.0214 | -0.2991 | 0.00 |
| v=2-perm-addc-xors-x-i | 66 | -0.0121 | -0.3176 | 0.00 |
| v=2-perm-addc-xsl-x | 46 | -0.0195 | -0.3023 | 0.00 |
| v=2-perm-addc-xsl-x-i | 56 | -0.0061 | -0.2765 | 0.00 |
| v=2-perm-addc-xsr-x | 122 | -0.0001 | -0.2599 | 0.00 |
| v=2-perm-addc-xsr-x-i | 142 | -0.0019 | -0.2671 | 0.00 |
| v=2-perm-addsl-addc-addsl | 58 | -0.0176 | -0.3240 | 0.00 |
| v=2-perm-addsl-addc-addsl-i | 64 | -0.0109 | -0.2994 | 0.00 |
| v=2-perm-addsl-addc-x | 62 | -0.0145 | -0.2926 | 0.00 |
| v=2-perm-addsl-addc-x-i | 72 | -0.0116 | -0.2804 | 0.00 |
| v=2-perm-addsl-addsl-addc | 52 | -0.0193 | -0.3034 | 0.00 |
| v=2-perm-addsl-addsl-addc-i | 54 | -0.0078 | -0.2949 | 0.00 |
| v=2-perm-addsl-addsl-addsl | 90 | -0.0153 | -0.2861 | 0.00 |
| v=2-perm-addsl-addsl-flip | 80 | -0.0029 | -0.2786 | 0.00 |
| v=2-perm-addsl-addsl-flip-i | 46 | -0.0149 | -0.2614 | 0.00 |
| v=2-perm-addsl-addsl-remad | 130 | +0.0009 | -0.2591 | 0.02 |
| v=2-perm-addsl-addsl-rot | 102 | -0.0018 | -0.2504 | 0.00 |
| v=2-perm-addsl-addsl-x | 148 | -0.0128 | -0.2716 | 0.00 |
| v=2-perm-addsl-addsl-xors | 48 | -0.0201 | -0.2831 | 0.00 |
| v=2-perm-addsl-addsl-xors-i | 50 | -0.0192 | -0.3121 | 0.00 |
| v=2-perm-addsl-addsl-xsl | 44 | -0.0158 | -0.2859 | 0.00 |
| v=2-perm-addsl-addsl-xsr | 124 | +0.0024 | -0.2442 | 0.01 |
| v=2-perm-addsl-flip-addsl | 82 | -0.0033 | -0.2873 | 0.00 |
| v=2-perm-addsl-flip-addsl-i | 54 | -0.0178 | -0.2904 | 0.00 |
| v=2-perm-addsl-flip-x | 78 | -0.0033 | -0.2857 | 0.00 |
| v=2-perm-addsl-flip-x-i | 50 | -0.0128 | -0.2530 | 0.00 |
| v=2-perm-addsl-remad-addsl | 132 | +0.0004 | -0.2517 | 0.02 |
| v=2-perm-addsl-remad-x | 218 | -0.0002 | -0.2576 | 0.00 |
| v=2-perm-addsl-rot-addsl | 84 | +0.0005 | -0.2745 | 0.01 |
| v=2-perm-addsl-rot-x | 214 | +0.0001 | -0.2436 | 0.00 |
| v=2-perm-addsl-x-x | 450 | -0.0074 | -0.2657 | 0.00 |
| v=2-perm-addsl-xors-addsl | 56 | -0.0195 | -0.2827 | 0.00 |
| v=2-perm-addsl-xors-addsl-i | 56 | -0.0171 | -0.3153 | 0.00 |
| v=2-perm-addsl-xors-x | 68 | -0.0214 | -0.2952 | 0.00 |
| v=2-perm-addsl-xors-x-i | 50 | -0.0207 | -0.3024 | 0.00 |
| v=2-perm-addsl-xsl-addsl | 56 | -0.0163 | -0.2746 | 0.00 |
| v=2-perm-addsl-xsl-x | 52 | -0.0181 | -0.3169 | 0.00 |
| v=2-perm-addsl-xsr-addsl | 116 | +0.0003 | -0.2475 | 0.02 |
| v=2-perm-addsl-xsr-x | 244 | -0.0018 | -0.2623 | 0.00 |
| v=2-perm-flip-addc-x | 82 | +0.0005 | -0.2905 | 0.01 |
| v=2-perm-flip-addc-x-i | 46 | -0.0129 | -0.2911 | 0.00 |
| v=2-perm-flip-addsl-addsl | 104 | +0.0005 | -0.2603 | 0.01 |
| v=2-perm-flip-addsl-addsl-i | 52 | -0.0171 | -0.3052 | 0.00 |
| v=2-perm-flip-addsl-x | 64 | -0.0049 | -0.2817 | 0.00 |
| v=2-perm-flip-addsl-x-i | 56 | -0.0168 | -0.3083 | 0.00 |
| v=2-perm-flip-flip-x | 56 | -0.0040 | -0.2821 | 0.00 |
| v=2-perm-flip-flip-x-i | 44 | -0.0170 | -0.3448 | 0.00 |
| v=2-perm-flip-remad-x | 120 | -0.0003 | -0.2453 | 0.00 |
| v=2-perm-flip-remad-x-i | 112 | +0.0002 | -0.2546 | 0.01 |
| v=2-perm-flip-rot-x | 106 | -0.0004 | -0.2493 | 0.00 |
| v=2-perm-flip-rot-x-i | 48 | -0.0123 | -0.2969 | 0.00 |
| v=2-perm-flip-x-x | 116 | -0.0088 | -0.2636 | 0.00 |
| v=2-perm-flip-x-x-i | 66 | -0.0115 | -0.2820 | 0.00 |
| v=2-perm-flip-xors-x | 82 | -0.0081 | -0.2722 | 0.00 |
| v=2-perm-flip-xors-x-i | 50 | -0.0118 | -0.2681 | 0.00 |
| v=2-perm-flip-xsl-x | 72 | -0.0066 | -0.2710 | 0.00 |
| v=2-perm-flip-xsl-x-i | 48 | -0.0133 | -0.2821 | 0.00 |
| v=2-perm-flip-xsr-x | 120 | -0.0008 | -0.2546 | 0.00 |
| v=2-perm-flip-xsr-x-i | 106 | -0.0014 | -0.2612 | 0.00 |
| v=2-perm-remad-addc-x | 114 | +0.0006 | -0.2643 | 0.01 |
| v=2-perm-remad-addc-x-i | 158 | -0.0015 | -0.2609 | 0.00 |
| v=2-perm-remad-addsl-addsl | 136 | +0.0021 | -0.2405 | 0.01 |
| v=2-perm-remad-addsl-x | 228 | +0.0015 | -0.2669 | 0.01 |
| v=2-perm-remad-flip-x | 132 | +0.0027 | -0.2583 | 0.01 |
| v=2-perm-remad-flip-x-i | 114 | +0.0030 | -0.2420 | 0.01 |
| v=2-perm-remad-remad-x | 142 | +0.0012 | -0.2534 | 0.01 |
| v=2-perm-remad-rot-x | 108 | -0.0014 | -0.2606 | 0.00 |
| v=2-perm-remad-x-x | 362 | +0.0012 | -0.2383 | 0.01 |
| v=2-perm-remad-xors-x | 138 | +0.0021 | -0.2698 | 0.01 |
| v=2-perm-remad-xors-x-i | 64 | -0.0057 | -0.2885 | 0.00 |
| v=2-perm-remad-xsl-x | 124 | +0.0012 | -0.2420 | 0.01 |
| v=2-perm-remad-xsr-x | 156 | +0.0020 | -0.2688 | 0.02 |
| v=2-perm-rot-addc-x | 90 | +0.0004 | -0.2476 | 0.01 |
| v=2-perm-rot-addc-x-i | 108 | +0.0008 | -0.2561 | 0.01 |
| v=2-perm-rot-addsl-addsl | 88 | +0.0002 | -0.2645 | 0.01 |
| v=2-perm-rot-addsl-x | 256 | -0.0013 | -0.2791 | 0.00 |
| v=2-perm-rot-flip-x | 110 | +0.0002 | -0.2486 | 0.01 |
| v=2-perm-rot-flip-x-i | 92 | -0.0011 | -0.2440 | 0.00 |
| v=2-perm-rot-remad-x | 100 | -0.0015 | -0.2517 | 0.00 |
| v=2-perm-rot-rot-x | 84 | -0.0014 | -0.2428 | 0.00 |
| v=2-perm-rot-x-x | 346 | +0.0010 | -0.2629 | 0.00 |
| v=2-perm-rot-xors-x | 114 | -0.0009 | -0.2655 | 0.00 |
| v=2-perm-rot-xors-x-i | 58 | -0.0055 | -0.2739 | 0.00 |
| v=2-perm-rot-xsl-x | 96 | +0.0009 | -0.2346 | 0.01 |
| v=2-perm-rot-xsr-x | 154 | +0.0009 | -0.2620 | 0.01 |
| v=2-perm-x-x-x | 686 | -0.0123 | -0.2692 | 0.00 |
| v=2-perm-xors-addc-x | 50 | -0.0207 | -0.2988 | 0.00 |
| v=2-perm-xors-addc-x-i | 56 | -0.0098 | -0.3212 | 0.00 |
| v=2-perm-xors-addsl-addsl | 54 | -0.0188 | -0.2942 | 0.00 |
| v=2-perm-xors-addsl-addsl-i | 52 | -0.0121 | -0.2834 | 0.00 |
| v=2-perm-xors-addsl-x | 64 | -0.0177 | -0.2847 | 0.00 |
| v=2-perm-xors-addsl-x-i | 56 | -0.0174 | -0.2929 | 0.00 |
| v=2-perm-xors-flip-x | 78 | -0.0027 | -0.2674 | 0.00 |
| v=2-perm-xors-flip-x-i | 50 | -0.0150 | -0.2701 | 0.00 |
| v=2-perm-xors-remad-x | 100 | -0.0013 | -0.2596 | 0.00 |
| v=2-perm-xors-remad-x-i | 88 | -0.0014 | -0.2414 | 0.00 |
| v=2-perm-xors-rot-x | 106 | +0.0012 | -0.2549 | 0.01 |
| v=2-perm-xors-rot-x-i | 82 | -0.0027 | -0.2638 | 0.00 |
| v=2-perm-xors-x-x | 126 | -0.0150 | -0.2721 | 0.00 |
| v=2-perm-xors-x-x-i | 74 | -0.0209 | -0.3004 | 0.00 |
| v=2-perm-xors-xors-x | 52 | -0.0123 | -0.2896 | 0.00 |
| v=2-perm-xors-xors-x-i | 60 | -0.0112 | -0.3060 | 0.00 |
| v=2-perm-xors-xsl-x | 54 | -0.0166 | -0.2937 | 0.00 |
| v=2-perm-xors-xsl-x-i | 46 | -0.0199 | -0.3105 | 0.00 |
| v=2-perm-xors-xsr-x | 106 | -0.0005 | -0.2527 | 0.00 |
| v=2-perm-xors-xsr-x-i | 100 | -0.0016 | -0.2601 | 0.00 |
| v=2-perm-xsl-addc-x | 48 | -0.0222 | -0.2977 | 0.00 |
| v=2-perm-xsl-addc-x-i | 52 | -0.0047 | -0.2586 | 0.00 |
| v=2-perm-xsl-addsl-addsl | 50 | -0.0152 | -0.3140 | 0.00 |
| v=2-perm-xsl-addsl-x | 56 | -0.0196 | -0.2761 | 0.00 |
| v=2-perm-xsl-flip-x | 64 | -0.0078 | -0.2971 | 0.00 |
| v=2-perm-xsl-flip-x-i | 48 | -0.0167 | -0.2722 | 0.00 |
| v=2-perm-xsl-remad-x | 76 | -0.0046 | -0.2638 | 0.00 |
| v=2-perm-xsl-rot-x | 92 | -0.0021 | -0.2394 | 0.00 |
| v=2-perm-xsl-x-x | 148 | -0.0147 | -0.2784 | 0.00 |
| v=2-perm-xsl-xors-x | 44 | -0.0175 | -0.2851 | 0.00 |
| v=2-perm-xsl-xors-x-i | 44 | -0.0198 | -0.3007 | 0.00 |
| v=2-perm-xsl-xsl-x | 52 | -0.0133 | -0.2787 | 0.00 |
| v=2-perm-xsl-xsr-x | 128 | -0.0023 | -0.2626 | 0.00 |
| v=2-perm-xsr-addc-x | 112 | -0.0000 | -0.2641 | 0.00 |
| v=2-perm-xsr-addc-x-i | 156 | +0.0007 | -0.2425 | 0.01 |
| v=2-perm-xsr-addsl-addsl | 102 | -0.0013 | -0.2557 | 0.00 |
| v=2-perm-xsr-addsl-x | 276 | -0.0013 | -0.2671 | 0.00 |
| v=2-perm-xsr-flip-x | 138 | +0.0012 | -0.2516 | 0.01 |
| v=2-perm-xsr-flip-x-i | 94 | -0.0030 | -0.2907 | 0.00 |
| v=2-perm-xsr-remad-x | 152 | +0.0001 | -0.2483 | 0.01 |
| v=2-perm-xsr-rot-x | 124 | +0.0006 | -0.2435 | 0.01 |
| v=2-perm-xsr-x-x | 408 | -0.0000 | -0.2663 | 0.00 |
| v=2-perm-xsr-xors-x | 120 | +0.0016 | -0.2645 | 0.01 |
| v=2-perm-xsr-xors-x-i | 78 | -0.0040 | -0.2736 | 0.00 |
| v=2-perm-xsr-xsl-x | 116 | -0.0021 | -0.2568 | 0.00 |
| v=2-perm-xsr-xsr-x | 180 | -0.0013 | -0.2542 | 0.00 |
| v=2w2madh-bs-addsl-x-x | 604 | +0.0037 | -0.0491 | 0.02 |
| v=2w2madh-bs-x-x-x | 1096 | +0.0027 | -0.0470 | 0.01 |
| v=2w2madt-bs-addc-x-x | 314 | -0.0005 | -0.0663 | 0.00 |
| v=2w2madt-bs-addc-x-x-i | 258 | -0.0027 | -0.0720 | 0.00 |
| v=2w2madt-bs-addsl-addsl-x | 388 | -0.0024 | -0.0590 | 0.00 |
| v=2w2madt-bs-addsl-x-x | 604 | -0.0026 | -0.0557 | 0.00 |
| v=2w2madt-bs-flip-x-x | 394 | +0.0005 | -0.0623 | 0.00 |
| v=2w2madt-bs-flip-x-x-i | 268 | -0.0018 | -0.0655 | 0.00 |
| v=2w2madt-bs-remad-x-x | 846 | +0.0069 | -0.0475 | 0.07 |
| v=2w2madt-bs-rot-x-x | 690 | +0.0032 | -0.0523 | 0.01 |
| v=2w2madt-bs-x-x-x | 832 | -0.0040 | -0.0570 | 0.00 |
| v=2w2madt-bs-xors-x-x | 332 | -0.0070 | -0.0671 | 0.00 |
| v=2w2madt-bs-xors-x-x-i | 184 | -0.0081 | -0.0733 | 0.00 |
| v=2w2madt-bs-xsl-x-x | 316 | -0.0038 | -0.0661 | 0.00 |
| v=2w2madt-bs-xsr-x-x | 588 | +0.0028 | -0.0616 | 0.00 |
| v=2w2madt-perm-x-x-x | 1300 | -0.0025 | -0.0774 | 0.00 |
| v=2w2madu-bs-addc-x-x | 358 | -0.0023 | -0.0605 | 0.00 |
| v=2w2madu-bs-addc-x-x-i | 180 | -0.0091 | -0.0597 | 0.00 |
| v=2w2madu-bs-addsl-addsl-x | 348 | +0.0010 | -0.0682 | 0.00 |
| v=2w2madu-bs-addsl-x-x | 524 | -0.0042 | -0.0762 | 0.00 |
| v=2w2madu-bs-flip-x-x | 346 | -0.0037 | -0.0643 | 0.00 |
| v=2w2madu-bs-flip-x-x-i | 222 | -0.0055 | -0.0649 | 0.00 |
| v=2w2madu-bs-remad-x-x | 554 | +0.0033 | -0.0501 | 0.01 |
| v=2w2madu-bs-rot-x-x | 546 | -0.0002 | -0.0522 | 0.00 |
| v=2w2madu-bs-x-x-x | 712 | -0.0038 | -0.0584 | 0.00 |
| v=2w2madu-bs-xors-x-x | 296 | -0.0051 | -0.0678 | 0.00 |
| v=2w2madu-bs-xors-x-x-i | 66 | -0.0216 | -0.1144 | 0.00 |
| v=2w2madu-bs-xsl-x-x | 356 | -0.0026 | -0.0648 | 0.00 |
| v=2w2madu-bs-xsr-x-x | 450 | -0.0032 | -0.0595 | 0.00 |
| v=2w2madu-perm-x-x-x | 1286 | -0.0012 | -0.0799 | 0.00 |
| v=2w2rot-bs-addc-x-x | 168 | -0.0082 | -0.0589 | 0.00 |
| v=2w2rot-bs-addc-x-x-i | 152 | -0.0044 | -0.0626 | 0.00 |
| v=2w2rot-bs-addsl-addsl-x | 212 | -0.0020 | -0.0676 | 0.00 |
| v=2w2rot-bs-addsl-x-x | 352 | -0.0089 | -0.0723 | 0.00 |
| v=2w2rot-bs-flip-x-x | 256 | +0.0019 | -0.0717 | 0.00 |
| v=2w2rot-bs-flip-x-x-i | 184 | -0.0072 | -0.0642 | 0.00 |
| v=2w2rot-bs-remad-x-x | 464 | +0.0057 | -0.0509 | 0.05 |
| v=2w2rot-bs-rot-x-x | 348 | +0.0018 | -0.0635 | 0.00 |
| v=2w2rot-bs-x-x-x | 814 | +0.0011 | -0.0514 | 0.01 |
| v=2w2rot-bs-xors-x-x | 190 | -0.0038 | -0.0696 | 0.00 |
| v=2w2rot-bs-xors-x-x-i | 68 | -0.0214 | -0.1124 | 0.00 |
| v=2w2rot-bs-xsl-x-x | 176 | -0.0067 | -0.0668 | 0.00 |
| v=2w2rot-bs-xsr-x-x | 390 | +0.0005 | -0.0540 | 0.00 |
| v=2w2rot-perm-x-x-x | 790 | +0.0007 | -0.0534 | 0.00 |
| v=4-bs-x-x-x | 1218 | -0.2131 | -0.8801 | 0.00 |
| v=4w2madh-bs-addc-x-x | 70 | -0.0484 | -0.4624 | 0.00 |
| v=4w2madh-bs-addc-x-x-i | 90 | -0.0504 | -0.4767 | 0.00 |
| v=4w2madh-bs-addsl-addsl-x | 326 | -0.0400 | -0.4477 | 0.00 |
| v=4w2madh-bs-addsl-x-x | 66 | -0.0435 | -0.4649 | 0.00 |
| v=4w2madh-bs-flip-x-x | 298 | -0.0429 | -0.4532 | 0.00 |
| v=4w2madh-bs-flip-x-x-i | 132 | -0.0456 | -0.4641 | 0.00 |
| v=4w2madh-bs-remad-x-x | 46 | -0.0435 | -0.5860 | 0.00 |
| v=4w2madh-bs-rot-x-x | 134 | -0.0379 | -0.4768 | 0.00 |
| v=4w2madh-bs-x-x-x | 632 | -0.0378 | -0.4232 | 0.00 |
| v=4w2madh-bs-xors-x-x | 50 | -0.0516 | -0.4925 | 0.00 |
| v=4w2madh-bs-xors-x-x-i | 62 | -0.0641 | -0.5435 | 0.00 |
| v=4w2madh-bs-xsl-x-x | 50 | -0.0447 | -0.4986 | 0.00 |
| v=4w2madh-bs-xsr-x-x | 140 | -0.0408 | -0.4708 | 0.00 |
| v=4w2madh-perm-addc-x-x | 48 | -0.0607 | -0.5519 | 0.00 |
| v=4w2madh-perm-addc-x-x-i | 46 | -0.0376 | -0.5360 | 0.00 |
| v=4w2madh-perm-addsl-addsl-x | 46 | -0.0541 | -0.5471 | 0.00 |
| v=4w2madh-perm-addsl-x-x | 46 | -0.0475 | -0.5483 | 0.00 |
| v=4w2madh-perm-flip-x-x | 46 | -0.0445 | -0.5142 | 0.00 |
| v=4w2madh-perm-flip-x-x-i | 44 | -0.0403 | -0.5545 | 0.00 |
| v=4w2madh-perm-remad-x-x | 52 | -0.0282 | -0.5350 | 0.00 |
| v=4w2madh-perm-rot-x-x | 44 | -0.0255 | -0.5446 | 0.00 |
| v=4w2madh-perm-x-x-x | 50 | -0.0446 | -0.5298 | 0.00 |
| v=4w2madh-perm-xors-x-x | 46 | -0.0433 | -0.5281 | 0.00 |
| v=4w2madh-perm-xors-x-x-i | 46 | -0.0451 | -0.5296 | 0.00 |
| v=4w2madh-perm-xsl-x-x | 46 | -0.0411 | -0.5352 | 0.00 |
| v=4w2madh-perm-xsr-x-x | 46 | -0.0338 | -0.5476 | 0.00 |
| v=4w2madt-bs-addc-x-x | 46 | -0.0793 | -0.4924 | 0.00 |
| v=4w2madt-bs-addc-x-x-i | 62 | -0.0436 | -0.5144 | 0.00 |
| v=4w2madt-bs-addsl-addsl-x | 52 | -0.1107 | -0.5755 | 0.00 |
| v=4w2madt-bs-addsl-x-x | 188 | -0.0983 | -0.4671 | 0.00 |
| v=4w2madt-bs-flip-x-x | 46 | -0.0680 | -0.5264 | 0.00 |
| v=4w2madt-bs-flip-x-x-i | 46 | -0.0827 | -0.4780 | 0.00 |
| v=4w2madt-bs-remad-x-x | 50 | -0.0413 | -0.5547 | 0.00 |
| v=4w2madt-bs-rot-x-x | 104 | -0.0386 | -0.4720 | 0.00 |
| v=4w2madt-bs-x-x-x | 284 | -0.0928 | -0.5051 | 0.00 |
| v=4w2madt-bs-xors-x-x | 48 | -0.0999 | -0.4961 | 0.00 |
| v=4w2madt-bs-xors-x-x-i | 72 | -0.0559 | -0.4891 | 0.00 |
| v=4w2madt-bs-xsl-x-x | 44 | -0.0906 | -0.4825 | 0.00 |
| v=4w2madt-bs-xsr-x-x | 52 | -0.0454 | -0.4948 | 0.00 |
| v=4w2madt-perm-addc-x-x | 46 | -0.1182 | -0.9699 | 0.00 |
| v=4w2madt-perm-addc-x-x-i | 44 | -0.0894 | -1.0184 | 0.00 |
| v=4w2madt-perm-addsl-addsl-x | 44 | -0.1269 | -0.9850 | 0.00 |
| v=4w2madt-perm-addsl-x-x | 46 | -0.1140 | -0.9238 | 0.00 |
| v=4w2madt-perm-flip-x-x | 46 | -0.0958 | -0.9802 | 0.00 |
| v=4w2madt-perm-flip-x-x-i | 46 | -0.1059 | -0.9417 | 0.00 |
| v=4w2madt-perm-remad-x-x | 46 | -0.0572 | -0.9293 | 0.00 |
| v=4w2madt-perm-rot-x-x | 44 | -0.0534 | -0.9511 | 0.00 |
| v=4w2madt-perm-x-x-x | 48 | -0.1083 | -0.9353 | 0.00 |
| v=4w2madt-perm-xors-x-x | 48 | -0.1181 | -0.9529 | 0.00 |
| v=4w2madt-perm-xors-x-x-i | 44 | -0.0926 | -0.9509 | 0.00 |
| v=4w2madt-perm-xsl-x-x | 44 | -0.1221 | -0.9862 | 0.00 |
| v=4w2madt-perm-xsr-x-x | 44 | -0.0589 | -0.9635 | 0.00 |
| v=4w2madu-bs-addc-x-x | 48 | -0.0944 | -0.4717 | 0.00 |
| v=4w2madu-bs-addc-x-x-i | 142 | -0.0994 | -0.4725 | 0.00 |
| v=4w2madu-bs-addsl-addsl-x | 46 | -0.1126 | -0.5413 | 0.00 |
| v=4w2madu-bs-addsl-x-x | 294 | -0.0952 | -0.4454 | 0.00 |
| v=4w2madu-bs-flip-x-x | 48 | -0.0698 | -0.4661 | 0.00 |
| v=4w2madu-bs-flip-x-x-i | 48 | -0.0827 | -0.4942 | 0.00 |
| v=4w2madu-bs-remad-x-x | 58 | -0.0462 | -0.5207 | 0.00 |
| v=4w2madu-bs-rot-x-x | 68 | -0.0458 | -0.4735 | 0.00 |
| v=4w2madu-bs-x-x-x | 540 | -0.0999 | -0.4334 | 0.00 |
| v=4w2madu-bs-xors-x-x | 48 | -0.0933 | -0.4847 | 0.00 |
| v=4w2madu-bs-xors-x-x-i | 70 | -0.1053 | -0.4895 | 0.00 |
| v=4w2madu-bs-xsl-x-x | 46 | -0.0990 | -0.4884 | 0.00 |
| v=4w2madu-bs-xsr-x-x | 96 | -0.0485 | -0.4741 | 0.00 |
| v=4w2madu-perm-addc-x-x | 46 | -0.1157 | -0.9371 | 0.00 |
| v=4w2madu-perm-addc-x-x-i | 44 | -0.0665 | -0.5354 | 0.00 |
| v=4w2madu-perm-addsl-addsl-x | 44 | -0.1102 | -0.9610 | 0.00 |
| v=4w2madu-perm-addsl-x-x | 44 | -0.1155 | -0.9424 | 0.00 |
| v=4w2madu-perm-flip-x-x | 48 | -0.0976 | -0.7464 | 0.00 |
| v=4w2madu-perm-flip-x-x-i | 48 | -0.0953 | -0.7413 | 0.00 |
| v=4w2madu-perm-remad-x-x | 94 | -0.0323 | -0.5084 | 0.00 |
| v=4w2madu-perm-rot-x-x | 46 | -0.0342 | -0.5274 | 0.00 |
| v=4w2madu-perm-x-x-x | 48 | -0.1218 | -0.9666 | 0.00 |
| v=4w2madu-perm-xors-x-x | 46 | -0.1123 | -0.9341 | 0.00 |
| v=4w2madu-perm-xors-x-x-i | 46 | -0.1167 | -0.6987 | 0.00 |
| v=4w2madu-perm-xsl-x-x | 44 | -0.1239 | -0.9611 | 0.00 |
| v=4w2madu-perm-xsr-x-x | 46 | -0.0303 | -0.5353 | 0.00 |
| v=4w2rot-bs-addc-x-x | 46 | -0.0782 | -0.5233 | 0.00 |
| v=4w2rot-bs-addc-x-x-i | 64 | -0.0528 | -0.4993 | 0.00 |
| v=4w2rot-bs-addsl-addsl-x | 46 | -0.0725 | -0.4957 | 0.00 |
| v=4w2rot-bs-addsl-x-x | 176 | -0.0571 | -0.4402 | 0.00 |
| v=4w2rot-bs-flip-x-x | 90 | -0.0517 | -0.4782 | 0.00 |
| v=4w2rot-bs-flip-x-x-i | 44 | -0.0609 | -0.5037 | 0.00 |
| v=4w2rot-bs-remad-x-x | 440 | -0.0366 | -0.4436 | 0.00 |
| v=4w2rot-bs-rot-x-x | 46 | -0.0512 | -0.5038 | 0.00 |
| v=4w2rot-bs-x-x-x | 440 | -0.0563 | -0.4390 | 0.00 |
| v=4w2rot-bs-xors-x-x | 48 | -0.0636 | -0.5417 | 0.00 |
| v=4w2rot-bs-xors-x-x-i | 48 | -0.0811 | -0.4971 | 0.00 |
| v=4w2rot-bs-xsl-x-x | 44 | -0.0756 | -0.7088 | 0.00 |
| v=4w2rot-bs-xsr-x-x | 88 | -0.0441 | -0.4870 | 0.00 |
| v=4w2rot-perm-addc-x-x | 48 | -0.0441 | -0.5488 | 0.00 |
| v=4w2rot-perm-addc-x-x-i | 62 | -0.0402 | -0.5471 | 0.00 |
| v=4w2rot-perm-addsl-addsl-x | 50 | -0.0524 | -0.5478 | 0.00 |
| v=4w2rot-perm-addsl-x-x | 46 | -0.0444 | -0.5558 | 0.00 |
| v=4w2rot-perm-flip-x-x | 46 | -0.0359 | -0.5407 | 0.00 |
| v=4w2rot-perm-flip-x-x-i | 50 | -0.0462 | -0.5342 | 0.00 |
| v=4w2rot-perm-remad-x-x | 58 | -0.0282 | -0.5366 | 0.00 |
| v=4w2rot-perm-rot-x-x | 44 | -0.0357 | -0.5328 | 0.00 |
| v=4w2rot-perm-x-x-x | 50 | -0.0454 | -0.5473 | 0.00 |
| v=4w2rot-perm-xors-x-x | 46 | -0.0525 | -0.5369 | 0.00 |
| v=4w2rot-perm-xors-x-x-i | 72 | -0.0576 | -0.5465 | 0.00 |
| v=4w2rot-perm-xsl-x-x | 48 | -0.0442 | -0.5606 | 0.00 |
| v=4w2rot-perm-xsr-x-x | 66 | -0.0295 | -0.5295 | 0.00 |
| v=4w3madh-bs-addc-x-x | 88 | -0.0306 | -0.4379 | 0.00 |
| v=4w3madh-bs-addc-x-x-i | 120 | -0.0283 | -0.4349 | 0.00 |
| v=4w3madh-bs-addsl-addsl-x | 154 | -0.0257 | -0.4259 | 0.00 |
| v=4w3madh-bs-addsl-x-x | 532 | -0.0236 | -0.4221 | 0.00 |
| v=4w3madh-bs-flip-x-x | 216 | -0.0254 | -0.4271 | 0.00 |
| v=4w3madh-bs-flip-x-x-i | 156 | -0.0239 | -0.4207 | 0.00 |
| v=4w3madh-bs-remad-x-x | 270 | -0.0192 | -0.4199 | 0.00 |
| v=4w3madh-bs-rot-x-x | 186 | -0.0228 | -0.4251 | 0.00 |
| v=4w3madh-bs-x-x-x | 270 | -0.0279 | -0.4261 | 0.00 |
| v=4w3madh-bs-xors-x-x | 62 | -0.0363 | -0.4679 | 0.00 |
| v=4w3madh-bs-xors-x-x-i | 130 | -0.0255 | -0.4301 | 0.00 |
| v=4w3madh-bs-xsl-x-x | 84 | -0.0241 | -0.4539 | 0.00 |
| v=4w3madh-bs-xsr-x-x | 72 | -0.0280 | -0.4576 | 0.00 |
| v=4w3madh-perm-addc-x-x | 46 | -0.0349 | -0.4557 | 0.00 |
| v=4w3madh-perm-addc-x-x-i | 86 | -0.0309 | -0.4432 | 0.00 |
| v=4w3madh-perm-addsl-addsl-x | 50 | -0.0404 | -0.4521 | 0.00 |
| v=4w3madh-perm-addsl-x-x | 112 | -0.0262 | -0.4455 | 0.00 |
| v=4w3madh-perm-flip-x-x | 58 | -0.0354 | -0.4520 | 0.00 |
| v=4w3madh-perm-flip-x-x-i | 46 | -0.0344 | -0.4819 | 0.00 |
| v=4w3madh-perm-remad-x-x | 60 | -0.0300 | -0.4612 | 0.00 |
| v=4w3madh-perm-rot-x-x | 236 | -0.0195 | -0.4321 | 0.00 |
| v=4w3madh-perm-x-x-x | 50 | -0.0347 | -0.4638 | 0.00 |
| v=4w3madh-perm-xors-x-x | 78 | -0.0275 | -0.4409 | 0.00 |
| v=4w3madh-perm-xors-x-x-i | 74 | -0.0287 | -0.4560 | 0.00 |
| v=4w3madh-perm-xsl-x-x | 56 | -0.0333 | -0.4525 | 0.00 |
| v=4w3madh-perm-xsr-x-x | 272 | -0.0189 | -0.4326 | 0.00 |
| v=4w3madt-bs-addc-x-x | 46 | -0.0720 | -0.5077 | 0.00 |
| v=4w3madt-bs-addc-x-x-i | 52 | -0.0434 | -0.4752 | 0.00 |
| v=4w3madt-bs-addsl-addsl-x | 46 | -0.0817 | -0.4641 | 0.00 |
| v=4w3madt-bs-addsl-x-x | 178 | -0.0771 | -0.4631 | 0.00 |
| v=4w3madt-bs-flip-x-x | 50 | -0.0908 | -0.5206 | 0.00 |
| v=4w3madt-bs-flip-x-x-i | 50 | -0.0780 | -0.4497 | 0.00 |
| v=4w3madt-bs-remad-x-x | 76 | -0.0283 | -0.4726 | 0.00 |
| v=4w3madt-bs-rot-x-x | 52 | -0.0290 | -0.4988 | 0.00 |
| v=4w3madt-bs-x-x-x | 164 | -0.0744 | -0.4822 | 0.00 |
| v=4w3madt-bs-xors-x-x | 48 | -0.0722 | -0.5005 | 0.00 |
| v=4w3madt-bs-xors-x-x-i | 66 | -0.0461 | -0.4727 | 0.00 |
| v=4w3madt-bs-xsl-x-x | 52 | -0.0709 | -0.4725 | 0.00 |
| v=4w3madt-bs-xsr-x-x | 62 | -0.0306 | -0.4808 | 0.00 |
| v=4w3madt-perm-addc-x-x | 46 | -0.1217 | -0.8997 | 0.00 |
| v=4w3madt-perm-addc-x-x-i | 46 | -0.1022 | -0.9211 | 0.00 |
| v=4w3madt-perm-addsl-addsl-x | 48 | -0.1277 | -0.9068 | 0.00 |
| v=4w3madt-perm-addsl-x-x | 50 | -0.1290 | -0.9163 | 0.00 |
| v=4w3madt-perm-flip-x-x | 46 | -0.1164 | -0.9539 | 0.00 |
| v=4w3madt-perm-flip-x-x-i | 50 | -0.1048 | -0.8511 | 0.00 |
| v=4w3madt-perm-remad-x-x | 50 | -0.0774 | -0.9148 | 0.00 |
| v=4w3madt-perm-rot-x-x | 46 | -0.0679 | -0.9047 | 0.00 |
| v=4w3madt-perm-x-x-x | 46 | -0.1317 | -0.8615 | 0.00 |
| v=4w3madt-perm-xors-x-x | 48 | -0.1213 | -0.9009 | 0.00 |
| v=4w3madt-perm-xors-x-x-i | 46 | -0.1478 | -1.0372 | 0.00 |
| v=4w3madt-perm-xsl-x-x | 44 | -0.1312 | -0.9097 | 0.00 |
| v=4w3madt-perm-xsr-x-x | 46 | -0.0752 | -0.9412 | 0.00 |
| v=4w3madu-bs-addc-x-x | 48 | -0.0855 | -0.4895 | 0.00 |
| v=4w3madu-bs-addc-x-x-i | 184 | -0.0667 | -0.4498 | 0.00 |
| v=4w3madu-bs-addsl-addsl-x | 50 | -0.0759 | -0.4678 | 0.00 |
| v=4w3madu-bs-addsl-x-x | 170 | -0.0728 | -0.4478 | 0.00 |
| v=4w3madu-bs-flip-x-x | 54 | -0.0602 | -0.4536 | 0.00 |
| v=4w3madu-bs-flip-x-x-i | 46 | -0.0820 | -0.4763 | 0.00 |
| v=4w3madu-bs-remad-x-x | 88 | -0.0420 | -0.4338 | 0.00 |
| v=4w3madu-bs-rot-x-x | 90 | -0.0363 | -0.4552 | 0.00 |
| v=4w3madu-bs-x-x-x | 144 | -0.0805 | -0.4866 | 0.00 |
| v=4w3madu-bs-xors-x-x | 46 | -0.0776 | -0.5051 | 0.00 |
| v=4w3madu-bs-xors-x-x-i | 64 | -0.1165 | -0.5619 | 0.00 |
| v=4w3madu-bs-xsl-x-x | 44 | -0.0740 | -0.5038 | 0.00 |
| v=4w3madu-bs-xsr-x-x | 160 | -0.0374 | -0.4309 | 0.00 |
| v=4w3madu-perm-addc-x-x | 46 | -0.1323 | -0.9182 | 0.00 |
| v=4w3madu-perm-addc-x-x-i | 48 | -0.0867 | -0.5398 | 0.00 |
| v=4w3madu-perm-addsl-addsl-x | 44 | -0.1305 | -0.9726 | 0.00 |
| v=4w3madu-perm-addsl-x-x | 44 | -0.1164 | -0.9066 | 0.00 |
| v=4w3madu-perm-flip-x-x | 44 | -0.1052 | -0.6751 | 0.00 |
| v=4w3madu-perm-flip-x-x-i | 48 | -0.1013 | -0.6622 | 0.00 |
| v=4w3madu-perm-remad-x-x | 46 | -0.0386 | -0.4629 | 0.00 |
| v=4w3madu-perm-rot-x-x | 46 | -0.0457 | -0.4665 | 0.00 |
| v=4w3madu-perm-x-x-x | 46 | -0.1140 | -0.9017 | 0.00 |
| v=4w3madu-perm-xors-x-x | 46 | -0.1228 | -0.9403 | 0.00 |
| v=4w3madu-perm-xors-x-x-i | 48 | -0.1141 | -0.5957 | 0.00 |
| v=4w3madu-perm-xsl-x-x | 44 | -0.1190 | -0.8546 | 0.00 |
| v=4w3madu-perm-xsr-x-x | 46 | -0.0427 | -0.4881 | 0.00 |
| v=4w3rot-bs-addc-x-x | 46 | -0.0484 | -0.5746 | 0.00 |
| v=4w3rot-bs-addc-x-x-i | 46 | -0.0456 | -0.5428 | 0.00 |
| v=4w3rot-bs-addsl-addsl-x | 50 | -0.0504 | -0.5161 | 0.00 |
| v=4w3rot-bs-addsl-x-x | 202 | -0.0428 | -0.4355 | 0.00 |
| v=4w3rot-bs-flip-x-x | 48 | -0.0433 | -0.4707 | 0.00 |
| v=4w3rot-bs-flip-x-x-i | 46 | -0.0531 | -0.5230 | 0.00 |
| v=4w3rot-bs-remad-x-x | 318 | -0.0282 | -0.4209 | 0.00 |
| v=4w3rot-bs-rot-x-x | 54 | -0.0485 | -0.4826 | 0.00 |
| v=4w3rot-bs-x-x-x | 112 | -0.0479 | -0.4581 | 0.00 |
| v=4w3rot-bs-xors-x-x | 50 | -0.0550 | -0.4937 | 0.00 |
| v=4w3rot-bs-xors-x-x-i | 54 | -0.0904 | -0.4984 | 0.00 |
| v=4w3rot-bs-xsl-x-x | 48 | -0.0523 | -0.4915 | 0.00 |
| v=4w3rot-bs-xsr-x-x | 48 | -0.0366 | -0.4819 | 0.00 |
| v=4w3rot-perm-addc-x-x | 48 | -0.0413 | -0.4594 | 0.00 |
| v=4w3rot-perm-addc-x-x-i | 126 | -0.0311 | -0.4278 | 0.00 |
| v=4w3rot-perm-addsl-addsl-x | 68 | -0.0381 | -0.4415 | 0.00 |
| v=4w3rot-perm-addsl-x-x | 68 | -0.0401 | -0.4585 | 0.00 |
| v=4w3rot-perm-flip-x-x | 66 | -0.0291 | -0.4545 | 0.00 |
| v=4w3rot-perm-flip-x-x-i | 44 | -0.0426 | -0.4580 | 0.00 |
| v=4w3rot-perm-remad-x-x | 46 | -0.0321 | -0.4787 | 0.00 |
| v=4w3rot-perm-rot-x-x | 50 | -0.0295 | -0.4583 | 0.00 |
| v=4w3rot-perm-x-x-x | 238 | -0.0392 | -0.4364 | 0.00 |
| v=4w3rot-perm-xors-x-x | 48 | -0.0412 | -0.4547 | 0.00 |
| v=4w3rot-perm-xors-x-x-i | 54 | -0.0449 | -0.4561 | 0.00 |
| v=4w3rot-perm-xsl-x-x | 62 | -0.0311 | -0.4448 | 0.00 |
| v=4w3rot-perm-xsr-x-x | 54 | -0.0296 | -0.4675 | 0.00 |
| v=4w4madh-bs-addc-x-x | 104 | -0.0251 | -0.4384 | 0.00 |
| v=4w4madh-bs-addc-x-x-i | 372 | -0.0222 | -0.4180 | 0.00 |
| v=4w4madh-bs-addsl-addsl-x | 144 | -0.0220 | -0.4378 | 0.00 |
| v=4w4madh-bs-addsl-x-x | 420 | -0.0214 | -0.4266 | 0.00 |
| v=4w4madh-bs-flip-x-x | 196 | -0.0208 | -0.4382 | 0.00 |
| v=4w4madh-bs-flip-x-x-i | 148 | -0.0270 | -0.4421 | 0.00 |
| v=4w4madh-bs-remad-x-x | 120 | -0.0191 | -0.4369 | 0.00 |
| v=4w4madh-bs-rot-x-x | 100 | -0.0251 | -0.4525 | 0.00 |
| v=4w4madh-bs-x-x-x | 826 | -0.0211 | -0.4152 | 0.00 |
| v=4w4madh-bs-xors-x-x | 226 | -0.0194 | -0.4230 | 0.00 |
| v=4w4madh-bs-xors-x-x-i | 118 | -0.0272 | -0.4474 | 0.00 |
| v=4w4madh-bs-xsl-x-x | 104 | -0.0258 | -0.4449 | 0.00 |
| v=4w4madh-bs-xsr-x-x | 190 | -0.0146 | -0.4272 | 0.00 |
| v=4w4madt-bs-addc-x-x | 54 | -0.0783 | -0.5045 | 0.00 |
| v=4w4madt-bs-addc-x-x-i | 64 | -0.0362 | -0.4697 | 0.00 |
| v=4w4madt-bs-addsl-addsl-x | 50 | -0.0658 | -0.4939 | 0.00 |
| v=4w4madt-bs-addsl-x-x | 118 | -0.0729 | -0.4809 | 0.00 |
| v=4w4madt-bs-flip-x-x | 70 | -0.0646 | -0.5009 | 0.00 |
| v=4w4madt-bs-flip-x-x-i | 80 | -0.0687 | -0.5029 | 0.00 |
| v=4w4madt-bs-remad-x-x | 70 | -0.0288 | -0.4736 | 0.00 |
| v=4w4madt-bs-rot-x-x | 78 | -0.0270 | -0.4804 | 0.00 |
| v=4w4madt-bs-x-x-x | 212 | -0.0690 | -0.4830 | 0.00 |
| v=4w4madt-bs-xors-x-x | 50 | -0.0736 | -0.5040 | 0.00 |
| v=4w4madt-bs-xors-x-x-i | 58 | -0.0655 | -0.5011 | 0.00 |
| v=4w4madt-bs-xsl-x-x | 48 | -0.0794 | -0.5071 | 0.00 |
| v=4w4madt-bs-xsr-x-x | 68 | -0.0301 | -0.4934 | 0.00 |
| v=4w4madt-perm-addc-x-x | 48 | -0.1157 | -0.8587 | 0.00 |
| v=4w4madt-perm-addc-x-x-i | 48 | -0.1025 | -0.8742 | 0.00 |
| v=4w4madt-perm-addsl-addsl-x | 44 | -0.1230 | -0.8917 | 0.00 |
| v=4w4madt-perm-addsl-x-x | 48 | -0.1117 | -0.8878 | 0.00 |
| v=4w4madt-perm-flip-x-x | 46 | -0.1133 | -0.8990 | 0.00 |
| v=4w4madt-perm-flip-x-x-i | 44 | -0.1247 | -0.8790 | 0.00 |
| v=4w4madt-perm-remad-x-x | 46 | -0.0658 | -0.8971 | 0.00 |
| v=4w4madt-perm-rot-x-x | 48 | -0.0628 | -0.9247 | 0.00 |
| v=4w4madt-perm-x-x-x | 44 | -0.1178 | -0.9151 | 0.00 |
| v=4w4madt-perm-xors-x-x | 50 | -0.1160 | -0.8558 | 0.00 |
| v=4w4madt-perm-xors-x-x-i | 44 | -0.1299 | -0.8511 | 0.00 |
| v=4w4madt-perm-xsl-x-x | 44 | -0.1154 | -0.8604 | 0.00 |
| v=4w4madt-perm-xsr-x-x | 46 | -0.0738 | -0.8447 | 0.00 |
| v=4w4madu-bs-addc-x-x | 62 | -0.0732 | -0.4524 | 0.00 |
| v=4w4madu-bs-addc-x-x-i | 370 | -0.0649 | -0.4540 | 0.00 |
| v=4w4madu-bs-addsl-addsl-x | 48 | -0.0740 | -0.4816 | 0.00 |
| v=4w4madu-bs-addsl-x-x | 132 | -0.0751 | -0.4893 | 0.00 |
| v=4w4madu-bs-flip-x-x | 108 | -0.0613 | -0.4847 | 0.00 |
| v=4w4madu-bs-flip-x-x-i | 120 | -0.0684 | -0.4501 | 0.00 |
| v=4w4madu-bs-remad-x-x | 132 | -0.0369 | -0.4478 | 0.00 |
| v=4w4madu-bs-rot-x-x | 154 | -0.0406 | -0.4411 | 0.00 |
| v=4w4madu-bs-x-x-x | 246 | -0.0707 | -0.4656 | 0.00 |
| v=4w4madu-bs-xors-x-x | 56 | -0.0837 | -0.5071 | 0.00 |
| v=4w4madu-bs-xors-x-x-i | 78 | -0.0850 | -0.4996 | 0.00 |
| v=4w4madu-bs-xsl-x-x | 54 | -0.0722 | -0.4875 | 0.00 |
| v=4w4madu-bs-xsr-x-x | 180 | -0.0390 | -0.4346 | 0.00 |
| v=4w4madu-perm-addc-x-x | 46 | -0.1218 | -0.9448 | 0.00 |
| v=4w4madu-perm-addc-x-x-i | 44 | -0.0914 | -0.4697 | 0.00 |
| v=4w4madu-perm-addsl-addsl-x | 46 | -0.1114 | -0.8235 | 0.00 |
| v=4w4madu-perm-addsl-x-x | 46 | -0.1183 | -0.8454 | 0.00 |
| v=4w4madu-perm-flip-x-x | 46 | -0.1096 | -0.6939 | 0.00 |
| v=4w4madu-perm-flip-x-x-i | 44 | -0.0937 | -0.6605 | 0.00 |
| v=4w4madu-perm-remad-x-x | 44 | -0.0438 | -0.4727 | 0.00 |
| v=4w4madu-perm-rot-x-x | 66 | -0.0406 | -0.4821 | 0.00 |
| v=4w4madu-perm-x-x-x | 44 | -0.1170 | -0.8819 | 0.00 |
| v=4w4madu-perm-xors-x-x | 44 | -0.1204 | -0.8230 | 0.00 |
| v=4w4madu-perm-xors-x-x-i | 46 | -0.1044 | -0.5685 | 0.00 |
| v=4w4madu-perm-xsl-x-x | 50 | -0.1208 | -0.9070 | 0.00 |
| v=4w4madu-perm-xsr-x-x | 48 | -0.0535 | -0.4780 | 0.00 |
| v=4w4rot-bs-addc-x-x | 48 | -0.0452 | -0.4865 | 0.00 |
| v=4w4rot-bs-addc-x-x-i | 54 | -0.0540 | -0.4458 | 0.00 |
| v=4w4rot-bs-addsl-addsl-x | 52 | -0.0616 | -0.4744 | 0.00 |
| v=4w4rot-bs-addsl-x-x | 46 | -0.0607 | -0.4765 | 0.00 |
| v=4w4rot-bs-flip-x-x | 46 | -0.0717 | -0.4922 | 0.00 |
| v=4w4rot-bs-flip-x-x-i | 48 | -0.0465 | -0.4741 | 0.00 |
| v=4w4rot-bs-remad-x-x | 174 | -0.0242 | -0.4313 | 0.00 |
| v=4w4rot-bs-rot-x-x | 66 | -0.0277 | -0.4535 | 0.00 |
| v=4w4rot-bs-x-x-x | 60 | -0.0583 | -0.4573 | 0.00 |
| v=4w4rot-bs-xors-x-x | 46 | -0.0612 | -0.4774 | 0.00 |
| v=4w4rot-bs-xors-x-x-i | 56 | -0.0718 | -0.4646 | 0.00 |
| v=4w4rot-bs-xsl-x-x | 50 | -0.0557 | -0.4758 | 0.00 |
| v=4w4rot-bs-xsr-x-x | 52 | -0.0437 | -0.4670 | 0.00 |
| v=4w4rot-perm-addc-x-x | 48 | -0.0452 | -0.4518 | 0.00 |
| v=4w4rot-perm-addc-x-x-i | 116 | -0.0339 | -0.4264 | 0.00 |
| v=4w4rot-perm-addsl-addsl-x | 62 | -0.0363 | -0.4386 | 0.00 |
| v=4w4rot-perm-addsl-x-x | 46 | -0.0366 | -0.4411 | 0.00 |
| v=4w4rot-perm-flip-x-x | 52 | -0.0335 | -0.4454 | 0.00 |
| v=4w4rot-perm-flip-x-x-i | 68 | -0.0352 | -0.4448 | 0.00 |
| v=4w4rot-perm-remad-x-x | 110 | -0.0231 | -0.4388 | 0.00 |
| v=4w4rot-perm-rot-x-x | 334 | -0.0205 | -0.4223 | 0.00 |
| v=4w4rot-perm-x-x-x | 100 | -0.0434 | -0.4559 | 0.00 |
| v=4w4rot-perm-xors-x-x | 50 | -0.0346 | -0.4488 | 0.00 |
| v=4w4rot-perm-xors-x-x-i | 90 | -0.0413 | -0.4471 | 0.00 |
| v=4w4rot-perm-xsl-x-x | 62 | -0.0418 | -0.4431 | 0.00 |
| v=4w4rot-perm-xsr-x-x | 112 | -0.0224 | -0.4429 | 0.00 |

Control check: of the main B0 rows in the top 1 % (dK ≥ -0.0032), 0 of 300 came from the random control share (10% of the set): the predictor's miss rate.

## B1 (seed 555 tiles 1000..1511: the selection set; scale = parabola over [0.9, 0.95, 1.0, 1.05, 1.1] x the rate's centre)

| K | mad K_eff | best dK (code) | best dK at VALU ≤ 4.25 | best dK at VALU ≤ 5.25 | refs dK |
|---|---|---|---|---|---|
| 2.0 | 1.9327 | +0.0112 (`v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`) | +0.0027 | +0.0027 | i8c +0.0096, gf2 +0.0207 |
| 2.5 | 2.4240 | +0.0093 (`v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`) | +0.0030 | +0.0030 | i8c +0.0113, gf2 +0.0242 |
| 3.0 | 2.9200 | +0.0068 (`v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`) | +0.0009 | +0.0009 | i8c +0.0117, gf2 +0.0285 |
| 3.5 | 3.4096 | +0.0073 (`v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`) | -0.0009 | -0.0009 | gf2 +0.0328, i8c +0.0157 |
| 4.0 | 3.9035 | +0.0047 (`v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`) | -0.0048 | -0.0048 | gf2 +0.0337, i8c +0.0150 |
| 5.0 | 4.8722 | +0.0071 (`v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`) | -0.0103 | -0.0103 | gf2 +0.0437, i8c +0.0241 |

Best B1 dK vs mad a family (VALU a weight, LDS reads a weight in brackets):

| K | V1 W1 | V2 LUT | V2 W1 | V2 W2 | V4 LUT | V4 W1 | V4 W2 | V4 W3 | V4 W4 |
|---|---|---|---|---|---|---|---|---|---|
| 2.0 | +0.0112 (7.25) | +0.0023 (3.12, 0.50 LDS) | -0.0046 (4.12) | +0.0021 (4.62) | -0.0680 (1.81, 0.25 LDS) | -0.2356 (1.06) | -0.0387 (2.81) | -0.0282 (4.31) | -0.0254 (4.56) |
| 2.5 | +0.0093 (7.25) | -0.0038 (2.62, 0.50 LDS) | -0.0236 (4.62) | -0.0050 (4.62) | -0.2925 (1.81, 0.25 LDS) | -0.3193 (1.06) | -0.0812 (2.81) | -0.0649 (4.31) | -0.0655 (4.56) |
| 3.0 | +0.0068 (7.25) | -0.0205 (3.62, 0.50 LDS) | -0.0669 (4.12) | -0.0197 (4.62) | – | -0.4282 (1.06) | -0.1592 (2.06) | -0.1382 (3.31) | -0.1320 (4.31) |
| 3.5 | +0.0073 (7.25) | -0.0358 (3.12, 0.50 LDS) | -0.0988 (2.62) | -0.0309 (4.12) | – | -0.5069 (1.06) | -0.2718 (2.31) | -0.2503 (4.31) | -0.2441 (4.56) |
| 4.0 | +0.0047 (7.25) | -0.0705 (3.12, 0.50 LDS) | -0.1403 (2.62) | -0.0536 (4.62) | – | -0.6798 (1.06) | -0.4315 (2.06) | -0.4432 (2.81) | -0.4370 (4.56) |
| 5.0 | +0.0071 (7.25) | – | – | – | – | – | – | – | – |

## B2 finals (seed 777, 4,096 tiles; paired dK vs mad L16 [90 % CI]); VALU = hand count a weight (GEMV c1)

| code | VALU | K2 | K2.5 | K3 | K3.5 | K4 | K5 |
|---|---|---|---|---|---|---|---|
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 7.25 | +0.0092 [+0.0087, +0.0098] | +0.0090 [+0.0084, +0.0096] | +0.0067 [+0.0062, +0.0074] | +0.0047 [+0.0040, +0.0053] | +0.0057 [+0.0050, +0.0064] | +0.0063 [+0.0053, +0.0073] |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 4.25 | +0.0020 [+0.0014, +0.0026] | +0.0022 [+0.0016, +0.0029] | +0.0014 [+0.0007, +0.0020] | -0.0024 [-0.0031, -0.0016] | -0.0032 [-0.0040, -0.0024] | -0.0145 [-0.0156, -0.0134] |
| `mad` | 4.25 | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 4.25 | +0.0023 [+0.0017, +0.0028] | +0.0023 [+0.0017, +0.0029] | -0.0023 [-0.0029, -0.0017] | -0.0030 [-0.0037, -0.0022] | -0.0044 [-0.0052, -0.0035] | -0.0097 [-0.0111, -0.0083] |
| `v=2;i=0;A=1572a1;B=3e473feb;o=xsl:19;o=-;o=-;t=lut;b=11;sh=6;F=/data/work/w359/run2/LUT/611485164.K2.5.L16.lut` | 3.62 | – | -0.0054 [-0.0061, -0.0047] | – | – | – | – |
| `v=2;i=0;A=1572a1;B=3e473feb;o=xsl:19;o=-;o=-;t=lut;b=11;sh=6;F=/data/work/w359/run2/LUT/611485164.K3.L16.lut` | 3.62 | – | – | -0.0206 [-0.0214, -0.0198] | – | – | – |
| `v=2;i=0;A=502a81;B=d868e562;o=xors:11;o=-;o=-;t=lut;b=11;sh=11;F=/data/work/w359/run2/LUT/724139942.K2.L16.lut` | 3.62 | -0.0011 [-0.0017, -0.0004] | – | – | – | – | – |
| `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K2.5.L16.lut` | 2.62 | – | -0.0065 [-0.0072, -0.0058] | – | – | – | – |
| `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K3.5.L16.lut` | 2.62 | – | – | – | -0.0388 [-0.0398, -0.0378] | – | – |
| `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K3.L16.lut` | 2.62 | – | – | -0.0220 [-0.0228, -0.0211] | – | – | – |
| `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K4.L16.lut` | 2.62 | – | – | – | – | -0.0775 [-0.0789, -0.0762] | – |
| `v=2;i=0;A=5c1d35;B=97be5156;o=-;o=-;o=-;w=2:rot:4;t=bs;M=303e3c3c.303e3c30` | 3.62 | -0.0169 [-0.0176, -0.0163] | -0.0215 [-0.0222, -0.0209] | -0.0359 [-0.0366, -0.0352] | -0.0440 [-0.0449, -0.0431] | -0.0621 [-0.0631, -0.0610] | – |
| `v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e` | 2.12 | -0.0301 [-0.0308, -0.0293] | -0.0502 [-0.0513, -0.0492] | -0.0802 [-0.0815, -0.0788] | -0.1171 [-0.1190, -0.1152] | -0.1608 [-0.1634, -0.1583] | – |
| `v=2;i=0;A=8db385;B=8960fbfe;o=addsl:22;o=-;o=-;w=2:madh:4:b41409/e5a927b4;t=bs;M=1f1f1f18.1f1f1f18` | 4.62 | -0.0060 [-0.0066, -0.0054] | -0.0144 [-0.0151, -0.0138] | -0.0247 [-0.0254, -0.0239] | -0.0422 [-0.0431, -0.0414] | -0.0567 [-0.0578, -0.0557] | – |
| `v=2;i=0;A=8db385;B=9961fdfd;o=addsl:22;o=-;o=-;w=2:madh:4:b41409/e5a927b4;t=bs;M=1f1f1f18.1f1f1f18` | 4.62 | -0.0059 [-0.0065, -0.0054] | -0.0140 [-0.0147, -0.0133] | -0.0250 [-0.0257, -0.0243] | -0.0418 [-0.0427, -0.0410] | -0.0559 [-0.0569, -0.0549] | – |
| `v=2;i=0;A=9a3875;B=5cc38840;o=addsl:25;o=-;o=-;w=2:madh:7:5111cf/39ce34c7;t=bs;M=303c3e3e.3f3c3e3e` | 4.62 | -0.0046 [-0.0052, -0.0040] | -0.0113 [-0.0120, -0.0107] | -0.0254 [-0.0261, -0.0247] | -0.0349 [-0.0357, -0.0341] | -0.0561 [-0.0571, -0.0552] | – |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 4.62 | -0.0037 [-0.0042, -0.0031] | -0.0086 [-0.0093, -0.0080] | -0.0210 [-0.0216, -0.0203] | -0.0346 [-0.0354, -0.0338] | -0.0522 [-0.0532, -0.0513] | – |
| `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K2.5.L16.lut` | 3.12 | – | -0.0054 [-0.0061, -0.0047] | – | – | – | – |
| `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K2.L16.lut` | 3.12 | +0.0004 [-0.0003, +0.0010] | – | – | – | – | – |
| `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K3.5.L16.lut` | 3.12 | – | – | – | -0.0385 [-0.0396, -0.0375] | – | – |
| `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K3.L16.lut` | 3.12 | – | – | -0.0214 [-0.0222, -0.0206] | – | – | – |
| `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K4.L16.lut` | 3.12 | – | – | – | – | -0.0708 [-0.0721, -0.0696] | – |
| `v=2;i=0;A=ba7867;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0013 [-0.0018, -0.0007] | -0.0090 [-0.0097, -0.0084] | -0.0218 [-0.0225, -0.0211] | -0.0390 [-0.0399, -0.0381] | -0.0626 [-0.0636, -0.0616] | – |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0015 [-0.0020, -0.0008] | -0.0076 [-0.0082, -0.0069] | -0.0234 [-0.0241, -0.0226] | -0.0352 [-0.0361, -0.0344] | -0.0552 [-0.0562, -0.0542] | – |
| `v=2;i=0;A=bc6927;B=1361b7bf;o=remad:15:3e354e;o=-;o=-;w=2:madt:0:178a09/c5d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0007 [-0.0012, -0.0001] | -0.0074 [-0.0080, -0.0067] | -0.0253 [-0.0260, -0.0246] | -0.0390 [-0.0399, -0.0382] | -0.0580 [-0.0590, -0.0570] | – |
| `v=2;i=0;A=bc6967;B=1361b7bd;o=remad:15:3f704e;o=-;o=-;w=2:madt:0:178a09/c5d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0081 [-0.0087, -0.0075] | -0.0089 [-0.0095, -0.0082] | -0.0228 [-0.0235, -0.0221] | -0.0376 [-0.0385, -0.0368] | -0.0576 [-0.0586, -0.0566] | – |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0013 [-0.0019, -0.0007] | -0.0076 [-0.0083, -0.0070] | -0.0216 [-0.0223, -0.0209] | -0.0359 [-0.0367, -0.0350] | -0.0585 [-0.0594, -0.0575] | – |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d9daa9;t=bs;M=3f3e3830.3f3e3030` | 4.62 | -0.0009 [-0.0014, -0.0003] | -0.0082 [-0.0088, -0.0075] | -0.0222 [-0.0229, -0.0215] | -0.0392 [-0.0400, -0.0383] | -0.0632 [-0.0642, -0.0622] | – |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0003 [-0.0009, +0.0003] | -0.0059 [-0.0066, -0.0053] | -0.0203 [-0.0210, -0.0195] | -0.0355 [-0.0363, -0.0347] | -0.0571 [-0.0581, -0.0561] | – |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:16:3e354e;o=-;o=-;w=2:madt:0:378a19/c5d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0080 [-0.0086, -0.0074] | -0.0122 [-0.0128, -0.0115] | -0.0249 [-0.0256, -0.0241] | -0.0378 [-0.0386, -0.0369] | -0.0577 [-0.0587, -0.0567] | – |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:16:3e374e;o=-;o=-;w=2:madt:0:178a09/c7d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0009 [-0.0014, -0.0003] | -0.0077 [-0.0083, -0.0071] | -0.0221 [-0.0228, -0.0214] | -0.0390 [-0.0398, -0.0381] | -0.0598 [-0.0608, -0.0588] | – |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:16:3e7546;o=-;o=-;w=2:madt:0:178a09/c7d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0007 [-0.0013, -0.0002] | -0.0074 [-0.0081, -0.0068] | -0.0236 [-0.0243, -0.0229] | -0.0379 [-0.0388, -0.0371] | -0.0594 [-0.0604, -0.0584] | – |
| `v=2;i=0;A=bc6967;B=1361bfbf;o=remad:16:3e354e;o=-;o=-;w=2:madt:0:178a09/c5d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0009 [-0.0015, -0.0004] | -0.0065 [-0.0071, -0.0059] | -0.0235 [-0.0242, -0.0228] | -0.0372 [-0.0381, -0.0364] | -0.0579 [-0.0588, -0.0568] | – |
| `v=2;i=0;A=bc6967;B=336193bf;o=remad:16:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d9daa9;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0008 [-0.0014, -0.0003] | -0.0087 [-0.0093, -0.0081] | -0.0236 [-0.0242, -0.0228] | -0.0377 [-0.0386, -0.0368] | -0.0594 [-0.0605, -0.0584] | – |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4.62 | -0.0012 [-0.0018, -0.0006] | -0.0078 [-0.0085, -0.0072] | -0.0212 [-0.0219, -0.0204] | -0.0358 [-0.0366, -0.0349] | -0.0574 [-0.0584, -0.0564] | – |
| `v=2;i=0;A=cd5cef;B=6e30b145;o=addsl:7;o=addsl:14;o=-;t=lut;b=11;sh=20;F=/data/work/w359/run2/LUT/216046388.K2.5.L16.lut` | 3.62 | – | -0.0071 [-0.0078, -0.0063] | – | – | – | – |
| `v=2;i=0;A=f01279;B=d9e9486a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c38` | 4.12 | -0.0088 [-0.0094, -0.0082] | -0.0142 [-0.0148, -0.0135] | -0.0242 [-0.0249, -0.0234] | -0.0359 [-0.0367, -0.0351] | -0.0533 [-0.0543, -0.0524] | – |
| `v=2;i=0;A=f01279;B=d9e9486a;o=-;o=-;o=-;w=2:madh:7:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c38` | 4.12 | -0.0126 [-0.0133, -0.0120] | -0.0200 [-0.0206, -0.0193] | -0.0308 [-0.0315, -0.0301] | -0.0391 [-0.0399, -0.0383] | -0.0550 [-0.0559, -0.0540] | – |
| `v=2;i=0;A=f01279;B=d9e9686a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c38` | 4.12 | -0.0085 [-0.0091, -0.0079] | -0.0145 [-0.0151, -0.0138] | -0.0236 [-0.0243, -0.0228] | -0.0348 [-0.0356, -0.0340] | -0.0519 [-0.0530, -0.0510] | – |
| `v=2;i=0;A=f01379;B=d9e9486a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c38` | 4.12 | -0.0084 [-0.0089, -0.0078] | -0.0114 [-0.0121, -0.0108] | -0.0227 [-0.0234, -0.0220] | -0.0347 [-0.0355, -0.0340] | -0.0590 [-0.0599, -0.0581] | – |
| `v=2;i=0;A=f09379;B=d9e9482a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c3f` | 4.12 | -0.0090 [-0.0096, -0.0084] | -0.0114 [-0.0121, -0.0108] | -0.0218 [-0.0225, -0.0211] | -0.0343 [-0.0351, -0.0335] | -0.0594 [-0.0603, -0.0586] | – |
| `v=2;i=0;A=f09379;B=d9e9486a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c3f` | 4.12 | -0.0088 [-0.0094, -0.0082] | -0.0112 [-0.0118, -0.0105] | -0.0213 [-0.0220, -0.0206] | -0.0340 [-0.0348, -0.0332] | -0.0577 [-0.0586, -0.0568] | – |
| `v=2;i=0;A=f09379;B=d9e9486a;o=-;o=-;o=-;w=2:madh:6:8f20a5/b14421e;t=bs;M=3c3e3c38.3c3e3c3f` | 4.12 | -0.0088 [-0.0094, -0.0082] | -0.0111 [-0.0118, -0.0105] | -0.0215 [-0.0221, -0.0208] | -0.0334 [-0.0342, -0.0327] | -0.0576 [-0.0585, -0.0568] | – |
| `v=2;i=0;A=f09379;B=d9ed4c2a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c3f` | 4.12 | -0.0093 [-0.0099, -0.0087] | -0.0115 [-0.0121, -0.0108] | -0.0213 [-0.0220, -0.0206] | -0.0331 [-0.0339, -0.0323] | -0.0580 [-0.0590, -0.0571] | – |
| `v=2;i=0;A=f09379;B=f9e94868;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c38` | 4.12 | -0.0091 [-0.0097, -0.0085] | -0.0109 [-0.0115, -0.0103] | -0.0221 [-0.0228, -0.0215] | -0.0340 [-0.0348, -0.0332] | -0.0589 [-0.0598, -0.0580] | – |
| `v=2;i=0;A=f09379;B=f9ea4828;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c38` | 4.12 | -0.0092 [-0.0098, -0.0086] | -0.0116 [-0.0122, -0.0109] | -0.0224 [-0.0231, -0.0217] | -0.0352 [-0.0360, -0.0343] | -0.0608 [-0.0618, -0.0598] | – |
| `v=2;i=0;A=f47ebd;B=911a514a;o=addsl:19;o=-;o=-;t=bs;M=3f3e3f3e` | 2.62 | -0.0256 [-0.0264, -0.0249] | -0.0409 [-0.0419, -0.0400] | -0.0712 [-0.0725, -0.0699] | -0.0968 [-0.0985, -0.0951] | -0.1372 [-0.1396, -0.1349] | – |
| `v=2;i=0;A=fc833f;B=c568fdd5;o=-;o=-;o=-;t=lut;b=11;sh=16;F=/data/work/w359/run2/LUT/920367363.K2.5.L16.lut` | 2.62 | – | -0.0070 [-0.0077, -0.0063] | – | – | – | – |
| `v=2;i=0;A=fc833f;B=c568fdd5;o=-;o=-;o=-;t=lut;b=11;sh=16;F=/data/work/w359/run2/LUT/920367363.K2.L16.lut` | 2.62 | +0.0002 [-0.0005, +0.0008] | – | – | – | – | – |
| `v=2;i=3;A=747459;B=eaa43d6;o=addc:4:fe0e80;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/62422318.K2.5.L16.lut` | 3.62 | – | -0.0069 [-0.0075, -0.0062] | – | – | – | – |
| `v=2;i=3;A=747459;B=eaa43d6;o=addc:4:fe0e80;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/62422318.K2.L16.lut` | 3.62 | -0.0007 [-0.0013, -0.0001] | – | – | – | – | – |
| `v=2;i=3;A=747459;B=eaa43d6;o=addc:4:fe0e80;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/62422318.K3.L16.lut` | 3.62 | – | – | -0.0233 [-0.0241, -0.0224] | – | – | – |
| `v=4;i=0;A=3cdea7;B=122b6cad;o=-;o=-;o=-;w=2:madh:6:ef2edf/1a0d51b5;t=bs;M=3f3f3f3f.3f3f3f3f` | 2.06 | -0.0580 [-0.0588, -0.0572] | -0.1028 [-0.1039, -0.1017] | -0.1560 [-0.1574, -0.1546] | -0.2796 [-0.2813, -0.2780] | -0.4312 [-0.4332, -0.4292] | – |
| `v=4;i=0;A=3cdea7;B=12abacbd;o=-;o=-;o=-;w=2:madh:6:ef2edf/1a0d51b5;t=bs;M=3f3f3f3f.3f3f3f3f` | 2.06 | -0.0575 [-0.0583, -0.0567] | -0.1021 [-0.1032, -0.1010] | -0.1561 [-0.1575, -0.1547] | -0.2798 [-0.2814, -0.2782] | -0.4301 [-0.4321, -0.4281] | – |
| `v=4;i=0;A=3cdea7;B=13a9acbd;o=-;o=-;o=-;w=2:madh:6:ef2edf/1a2d5135;t=bs;M=3f3f3f3f.3f3f3f3f` | 2.06 | -0.0571 [-0.0579, -0.0563] | -0.1030 [-0.1040, -0.1020] | -0.1565 [-0.1579, -0.1551] | -0.2798 [-0.2816, -0.2781] | -0.4299 [-0.4320, -0.4279] | – |
| `v=4;i=0;A=4b87db;B=baf00895;o=xsr:22;o=-;o=-;t=lut;b=10;sh=16;F=/data/work/w359/run2/LUT/58608196.K2.L16.lut` | 1.81 | -0.0694 [-0.0703, -0.0684] | – | – | – | – | – |
| `v=4;i=0;A=733c35;B=d22334e5;o=-;o=-;o=-;w=2:rot:28;t=bs;M=7c7f7f7c.7f7f7f7c` | 1.81 | -0.1099 [-0.1109, -0.1090] | -0.1259 [-0.1270, -0.1247] | -0.1925 [-0.1938, -0.1911] | -0.2781 [-0.2798, -0.2764] | -0.4413 [-0.4433, -0.4392] | – |
| `v=4;i=0;A=884b3b;B=31c371d7;o=-;o=-;o=-;t=bs;M=3f3e3e3f` | 1.06 | -0.2261 [-0.2274, -0.2247] | -0.3184 [-0.3201, -0.3166] | -0.4145 [-0.4167, -0.4122] | -0.5052 [-0.5080, -0.5025] | -0.6797 [-0.6830, -0.6764] | – |
| `v=4;i=0;A=884b3b;B=320b73d6;o=-;o=-;o=-;t=bs;M=3f3f3e3f` | 1.06 | -0.2269 [-0.2283, -0.2255] | -0.3179 [-0.3197, -0.3162] | -0.4140 [-0.4161, -0.4118] | -0.5026 [-0.5054, -0.4998] | -0.6742 [-0.6776, -0.6710] | – |
| `v=4;i=0;A=884b3b;B=324b7356;o=-;o=-;o=-;t=bs;M=3f3e3e3f` | 1.06 | -0.2273 [-0.2287, -0.2259] | -0.3182 [-0.3200, -0.3165] | -0.4141 [-0.4162, -0.4119] | -0.5048 [-0.5077, -0.5020] | -0.6797 [-0.6831, -0.6765] | – |
| `v=4;i=0;A=a94675;B=331e7c12;o=-;o=-;o=-;w=2:madt:0:52dfa5/b1119f29;t=bs;M=7e7f7078.7e7f7078` | 1.81 | -0.1066 [-0.1075, -0.1057] | -0.1497 [-0.1508, -0.1485] | -0.1848 [-0.1861, -0.1833] | -0.2925 [-0.2944, -0.2906] | -0.5312 [-0.5335, -0.5288] | – |
| `v=4;i=0;A=b206c3;B=a7969072;o=addsl:31;o=-;o=-;w=2:madu:0:d1dc51/c5ffd064;t=bs;M=7c787f7f.7c787f7f` | 2.06 | -0.1063 [-0.1073, -0.1054] | -0.1406 [-0.1417, -0.1395] | -0.2207 [-0.2222, -0.2193] | -0.2723 [-0.2741, -0.2705] | -0.4510 [-0.4531, -0.4487] | – |
| `v=4;i=0;A=dce9dd;B=3b4be71e;o=addsl:2;o=-;o=-;t=lut;b=10;sh=17;F=/data/work/w359/run2/LUT/291561867.K2.L16.lut` | 1.56 | -0.0714 [-0.0724, -0.0705] | – | – | – | – | – |
| `v=4;i=0;A=ed2733;B=408e43a0;o=-;o=-;o=-;w=2:madu:0:7e1775/b4940b8d;t=bs;M=7e7e7c7e.7e7e7c7e` | 1.81 | -0.1156 [-0.1165, -0.1148] | -0.1508 [-0.1519, -0.1496] | -0.2948 [-0.2963, -0.2933] | -0.3153 [-0.3170, -0.3135] | -0.4301 [-0.4322, -0.4280] | – |
| `v=4;i=0;A=f098ed;B=d223599b;o=-;o=-;o=-;t=lut;b=10;sh=3;F=/data/work/w359/run2/LUT/693622642.K2.5.L16.lut` | 1.31 | – | -0.2881 [-0.2894, -0.2867] | – | – | – | – |
| `v=4;i=0;A=f098ed;B=d223599b;o=-;o=-;o=-;t=lut;b=10;sh=3;F=/data/work/w359/run2/LUT/693622642.K2.L16.lut` | 1.31 | -0.1148 [-0.1158, -0.1139] | – | – | – | – | – |
| `gf2` | nan | +0.0192 [+0.0186, +0.0198] | +0.0231 [+0.0224, +0.0238] | +0.0286 [+0.0278, +0.0294] | +0.0312 [+0.0303, +0.0320] | +0.0336 [+0.0325, +0.0346] | +0.0421 [+0.0404, +0.0439] |
| `i8c` | nan | +0.0076 [+0.0070, +0.0082] | +0.0106 [+0.0099, +0.0112] | +0.0116 [+0.0109, +0.0123] | +0.0132 [+0.0124, +0.0140] | +0.0144 [+0.0135, +0.0152] | +0.0249 [+0.0237, +0.0260] |

mad L16 absolute K_eff (B2 tiles): K2 1.9303, K2.5 2.4213, K3 2.9168, K3.5 3.4077, K4 3.8987, K5 4.8653

## Frontier per rate (L16): codes not beaten on both K_eff and cost; dominance by the pre-registered rule

Rule (README): at a rate, a code dominates mad if (a) dK ≥ 0 (CI) and every measured time ≤ mad, or (b) dK > +0.01 at ≤ 1.02× mad's time on every bench, or (c) every time ≤ 0.9× mad at dK ≥ −0.002. dK judged on the B2 lower CI bound for (a) / (b), the point for (c).

**K2**
- `v=4;i=0;A=884b3b;B=31c371d7;o=-;o=-;o=-;t=bs;M=3f3e3e3f`: dK -0.2261 [-0.2274, -0.2247]; VALU ×0.25; time pending
- `v=4;i=0;A=f098ed;B=d223599b;o=-;o=-;o=-;t=lut;b=10;sh=3;F=/data/work/w359/run2/LUT/693622642.K2.L16.lut`: dK -0.1148 [-0.1158, -0.1139]; VALU ×0.31; time pending
- `v=4;i=0;A=dce9dd;B=3b4be71e;o=addsl:2;o=-;o=-;t=lut;b=10;sh=17;F=/data/work/w359/run2/LUT/291561867.K2.L16.lut`: dK -0.0714 [-0.0724, -0.0705]; VALU ×0.37; time pending
- `v=4;i=0;A=4b87db;B=baf00895;o=xsr:22;o=-;o=-;t=lut;b=10;sh=16;F=/data/work/w359/run2/LUT/58608196.K2.L16.lut`: dK -0.0694 [-0.0703, -0.0684]; VALU ×0.43; time pending
- `v=4;i=0;A=3cdea7;B=13a9acbd;o=-;o=-;o=-;w=2:madh:6:ef2edf/1a2d5135;t=bs;M=3f3f3f3f.3f3f3f3f`: dK -0.0571 [-0.0579, -0.0563]; VALU ×0.49; time pending
- `v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e`: dK -0.0301 [-0.0308, -0.0293]; VALU ×0.50; time pending
- `v=2;i=0;A=fc833f;B=c568fdd5;o=-;o=-;o=-;t=lut;b=11;sh=16;F=/data/work/w359/run2/LUT/920367363.K2.L16.lut`: dK +0.0002 [-0.0005, +0.0008]; VALU ×0.62; time pending
- `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K2.L16.lut`: dK +0.0004 [-0.0003, +0.0010]; VALU ×0.74; time pending
- `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18`: dK +0.0023 [+0.0017, +0.0028]; VALU ×1.00; time pending
- `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`: dK +0.0092 [+0.0087, +0.0098]; VALU ×1.71; time pending
**K2.5**
- `v=4;i=0;A=884b3b;B=320b73d6;o=-;o=-;o=-;t=bs;M=3f3f3e3f`: dK -0.3179 [-0.3197, -0.3162]; VALU ×0.25; time pending
- `v=4;i=0;A=f098ed;B=d223599b;o=-;o=-;o=-;t=lut;b=10;sh=3;F=/data/work/w359/run2/LUT/693622642.K2.5.L16.lut`: dK -0.2881 [-0.2894, -0.2867]; VALU ×0.31; time pending
- `v=4;i=0;A=733c35;B=d22334e5;o=-;o=-;o=-;w=2:rot:28;t=bs;M=7c7f7f7c.7f7f7f7c`: dK -0.1259 [-0.1270, -0.1247]; VALU ×0.43; time pending
- `v=4;i=0;A=3cdea7;B=12abacbd;o=-;o=-;o=-;w=2:madh:6:ef2edf/1a0d51b5;t=bs;M=3f3f3f3f.3f3f3f3f`: dK -0.1021 [-0.1032, -0.1010]; VALU ×0.49; time pending
- `v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e`: dK -0.0502 [-0.0513, -0.0492]; VALU ×0.50; time pending
- `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K2.5.L16.lut`: dK -0.0065 [-0.0072, -0.0058]; VALU ×0.62; time pending
- `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K2.5.L16.lut`: dK -0.0054 [-0.0061, -0.0047]; VALU ×0.74; time pending
- `v=2;i=0;A=1572a1;B=3e473feb;o=xsl:19;o=-;o=-;t=lut;b=11;sh=6;F=/data/work/w359/run2/LUT/611485164.K2.5.L16.lut`: dK -0.0054 [-0.0061, -0.0047]; VALU ×0.85; time pending
- `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18`: dK +0.0023 [+0.0017, +0.0029]; VALU ×1.00; time pending
- `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`: dK +0.0090 [+0.0084, +0.0096]; VALU ×1.71; time pending
**K3**
- `v=4;i=0;A=884b3b;B=320b73d6;o=-;o=-;o=-;t=bs;M=3f3f3e3f`: dK -0.4140 [-0.4161, -0.4118]; VALU ×0.25; time pending
- `v=4;i=0;A=a94675;B=331e7c12;o=-;o=-;o=-;w=2:madt:0:52dfa5/b1119f29;t=bs;M=7e7f7078.7e7f7078`: dK -0.1848 [-0.1861, -0.1833]; VALU ×0.43; time pending
- `v=4;i=0;A=3cdea7;B=122b6cad;o=-;o=-;o=-;w=2:madh:6:ef2edf/1a0d51b5;t=bs;M=3f3f3f3f.3f3f3f3f`: dK -0.1560 [-0.1574, -0.1546]; VALU ×0.49; time pending
- `v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e`: dK -0.0802 [-0.0815, -0.0788]; VALU ×0.50; time pending
- `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K3.L16.lut`: dK -0.0220 [-0.0228, -0.0211]; VALU ×0.62; time pending
- `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K3.L16.lut`: dK -0.0214 [-0.0222, -0.0206]; VALU ×0.74; time pending
- `v=2;i=0;A=1572a1;B=3e473feb;o=xsl:19;o=-;o=-;t=lut;b=11;sh=6;F=/data/work/w359/run2/LUT/611485164.K3.L16.lut`: dK -0.0206 [-0.0214, -0.0198]; VALU ×0.85; time pending
- `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18`: dK +0.0014 [+0.0007, +0.0020]; VALU ×1.00; time pending
- `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`: dK +0.0067 [+0.0062, +0.0074]; VALU ×1.71; time pending
**K3.5**
- `v=4;i=0;A=884b3b;B=320b73d6;o=-;o=-;o=-;t=bs;M=3f3f3e3f`: dK -0.5026 [-0.5054, -0.4998]; VALU ×0.25; time pending
- `v=4;i=0;A=733c35;B=d22334e5;o=-;o=-;o=-;w=2:rot:28;t=bs;M=7c7f7f7c.7f7f7f7c`: dK -0.2781 [-0.2798, -0.2764]; VALU ×0.43; time pending
- `v=4;i=0;A=b206c3;B=a7969072;o=addsl:31;o=-;o=-;w=2:madu:0:d1dc51/c5ffd064;t=bs;M=7c787f7f.7c787f7f`: dK -0.2723 [-0.2741, -0.2705]; VALU ×0.49; time pending
- `v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e`: dK -0.1171 [-0.1190, -0.1152]; VALU ×0.50; time pending
- `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K3.5.L16.lut`: dK -0.0388 [-0.0398, -0.0378]; VALU ×0.62; time pending
- `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K3.5.L16.lut`: dK -0.0385 [-0.0396, -0.0375]; VALU ×0.74; time pending
- `v=2;i=0;A=f09379;B=d9ed4c2a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c3f`: dK -0.0331 [-0.0339, -0.0323]; VALU ×0.97; time pending
- `v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f`: dK -0.0000 [-0.0000, +0.0000]; VALU ×1.00; time pending
- `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`: dK +0.0047 [+0.0040, +0.0053]; VALU ×1.71; time pending
**K4**
- `v=4;i=0;A=884b3b;B=320b73d6;o=-;o=-;o=-;t=bs;M=3f3f3e3f`: dK -0.6742 [-0.6776, -0.6710]; VALU ×0.25; time pending
- `v=4;i=0;A=ed2733;B=408e43a0;o=-;o=-;o=-;w=2:madu:0:7e1775/b4940b8d;t=bs;M=7e7e7c7e.7e7e7c7e`: dK -0.4301 [-0.4322, -0.4280]; VALU ×0.43; time pending
- `v=4;i=0;A=3cdea7;B=13a9acbd;o=-;o=-;o=-;w=2:madh:6:ef2edf/1a2d5135;t=bs;M=3f3f3f3f.3f3f3f3f`: dK -0.4299 [-0.4320, -0.4279]; VALU ×0.49; time pending
- `v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e`: dK -0.1608 [-0.1634, -0.1583]; VALU ×0.50; time pending
- `v=2;i=0;A=5b223b;B=1059dd6e;o=-;o=-;o=-;t=lut;b=11;sh=8;F=/data/work/w359/run2/LUT/263461946.K4.L16.lut`: dK -0.0775 [-0.0789, -0.0762]; VALU ×0.62; time pending
- `v=2;i=0;A=b4d163;B=aac316bf;o=addsl:2;o=-;o=-;t=lut;b=11;sh=9;F=/data/work/w359/run2/LUT/999726708.K4.L16.lut`: dK -0.0708 [-0.0721, -0.0696]; VALU ×0.74; time pending
- `v=2;i=0;A=5c1d35;B=97be5156;o=-;o=-;o=-;w=2:rot:4;t=bs;M=303e3c3c.303e3c30`: dK -0.0621 [-0.0631, -0.0610]; VALU ×0.85; time pending
- `v=2;i=0;A=f01279;B=d9e9686a;o=-;o=-;o=-;w=2:madh:6:8f20a5/314421e;t=bs;M=3c3e3c38.3c3e3c38`: dK -0.0519 [-0.0530, -0.0510]; VALU ×0.97; time pending
- `v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f`: dK -0.0000 [-0.0000, +0.0000]; VALU ×1.00; time pending
- `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`: dK +0.0057 [+0.0050, +0.0064]; VALU ×1.71; time pending
**K5**
- `v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f`: dK -0.0000 [-0.0000, +0.0000]; VALU ×1.00; time pending
- `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`: dK +0.0063 [+0.0053, +0.0073]; VALU ×1.71; time pending

**Smallest code sets** (cost ≤ mad: time ×1.02 if measured, else VALU ≤ 4.25; objective Σ over rates of the best dK ≥ 0); all frontier codes: 0.0059
- 1: 0.0056 (95 %): `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18`
- 2: 0.0059 (100 %): `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18`; `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18`
- 3: 0.0059 (100 %): `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e`; `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18`; `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18`

## Window L (seed 777): dK vs mad L16 on the same tiles; L20 exact (scale picked on 128 seed-555 tiles), L24 beam (B = 65536, the L16 scale); encode cost = window evaluations a weight vs mad L16 exact (2^17)

| code | K | L | enc | dK vs mad L16 [90 % CI] | dK vs mad same L | evals × mad L16 |
|---|---|---|---|---|---|---|
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 2 | 20 | exact | +0.0196 [+0.0180, +0.0211] | +0.0062 | 16 |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2 | 20 | exact | +0.0161 [+0.0146, +0.0176] | +0.0027 | 16 |
| `mad` | 2 | 20 | exact | +0.0134 [+0.0118, +0.0149] | -0.0000 | 16 |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2 | 20 | exact | +0.0095 [+0.0080, +0.0111] | -0.0039 | 16 |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 2 | 20 | exact | +0.0171 [+0.0155, +0.0186] | +0.0037 | 16 |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2 | 20 | exact | +0.0160 [+0.0145, +0.0175] | +0.0026 | 16 |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 2 | 20 | exact | +0.0178 [+0.0163, +0.0192] | +0.0044 | 16 |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2 | 20 | exact | +0.0169 [+0.0152, +0.0184] | +0.0035 | 16 |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2 | 20 | exact | +0.0166 [+0.0151, +0.0181] | +0.0032 | 16 |
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 2 | 24 | beam 65536 | +0.0123 [+0.0083, +0.0162] | -0.0064 | nan |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2 | 24 | beam 65536 | +0.0031 [-0.0012, +0.0071] | -0.0156 | nan |
| `mad` | 2 | 24 | beam 65536 | +0.0187 [+0.0153, +0.0219] | -0.0000 | nan |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2 | 24 | beam 65536 | +0.0012 [-0.0034, +0.0059] | -0.0175 | nan |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 2 | 24 | beam 65536 | +0.0007 [-0.0041, +0.0055] | -0.0180 | nan |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2 | 24 | beam 65536 | +0.0071 [+0.0030, +0.0110] | -0.0116 | nan |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 2 | 24 | beam 65536 | +0.0098 [+0.0054, +0.0137] | -0.0089 | nan |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2 | 24 | beam 65536 | +0.0103 [+0.0057, +0.0151] | -0.0084 | nan |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2 | 24 | beam 65536 | +0.0111 [+0.0066, +0.0153] | -0.0076 | nan |
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 2.5 | 20 | exact | +0.0258 [+0.0241, +0.0275] | +0.0052 | 16 |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2.5 | 20 | exact | +0.0210 [+0.0193, +0.0227] | +0.0004 | 16 |
| `mad` | 2.5 | 20 | exact | +0.0206 [+0.0189, +0.0223] | -0.0000 | 16 |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2.5 | 20 | exact | +0.0132 [+0.0115, +0.0149] | -0.0073 | 16 |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 2.5 | 20 | exact | +0.0197 [+0.0181, +0.0214] | -0.0008 | 16 |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 20 | exact | +0.0195 [+0.0179, +0.0212] | -0.0011 | 16 |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 20 | exact | +0.0205 [+0.0189, +0.0222] | -0.0000 | 16 |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 20 | exact | +0.0195 [+0.0178, +0.0211] | -0.0011 | 16 |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 20 | exact | +0.0200 [+0.0183, +0.0216] | -0.0006 | 16 |
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 2.5 | 24 | beam 65536 | +0.0188 [+0.0150, +0.0225] | +0.0016 | nan |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2.5 | 24 | beam 65536 | +0.0016 [-0.0031, +0.0065] | -0.0155 | nan |
| `mad` | 2.5 | 24 | beam 65536 | +0.0172 [+0.0131, +0.0215] | -0.0000 | nan |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 2.5 | 24 | beam 65536 | +0.0032 [-0.0016, +0.0081] | -0.0140 | nan |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 2.5 | 24 | beam 65536 | +0.0160 [+0.0117, +0.0201] | -0.0012 | nan |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 24 | beam 65536 | +0.0109 [+0.0066, +0.0155] | -0.0062 | nan |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 24 | beam 65536 | +0.0179 [+0.0143, +0.0215] | +0.0007 | nan |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 24 | beam 65536 | +0.0192 [+0.0156, +0.0230] | +0.0021 | nan |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 2.5 | 24 | beam 65536 | +0.0175 [+0.0131, +0.0215] | +0.0003 | nan |
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 3 | 20 | exact | +0.0213 [+0.0197, +0.0230] | +0.0008 | 16 |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 3 | 20 | exact | +0.0174 [+0.0155, +0.0192] | -0.0031 | 16 |
| `mad` | 3 | 20 | exact | +0.0205 [+0.0189, +0.0223] | -0.0000 | 16 |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 3 | 20 | exact | +0.0097 [+0.0081, +0.0115] | -0.0108 | 16 |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 3 | 20 | exact | +0.0133 [+0.0115, +0.0151] | -0.0073 | 16 |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 3 | 20 | exact | +0.0129 [+0.0111, +0.0148] | -0.0076 | 16 |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 3 | 20 | exact | +0.0135 [+0.0118, +0.0154] | -0.0070 | 16 |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 3 | 20 | exact | +0.0136 [+0.0118, +0.0154] | -0.0070 | 16 |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 3 | 20 | exact | +0.0136 [+0.0117, +0.0155] | -0.0070 | 16 |
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 3 | 24 | beam 65536 | +0.0150 [+0.0109, +0.0188] | +0.0050 | nan |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 3 | 24 | beam 65536 | -0.0019 [-0.0071, +0.0030] | -0.0119 | nan |
| `mad` | 3 | 24 | beam 65536 | +0.0100 [+0.0054, +0.0145] | -0.0000 | nan |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 3 | 24 | beam 65536 | -0.0029 [-0.0082, +0.0022] | -0.0128 | nan |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 3 | 24 | beam 65536 | +0.0173 [+0.0135, +0.0210] | +0.0073 | nan |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 3 | 24 | beam 65536 | +0.0170 [+0.0136, +0.0205] | +0.0071 | nan |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 3 | 24 | beam 65536 | +0.0179 [+0.0146, +0.0212] | +0.0079 | nan |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 3 | 24 | beam 65536 | +0.0168 [+0.0129, +0.0208] | +0.0068 | nan |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 3 | 24 | beam 65536 | +0.0167 [+0.0127, +0.0208] | +0.0067 | nan |
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 4 | 20 | exact | +0.0270 [+0.0251, +0.0289] | +0.0029 | 16 |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 4 | 20 | exact | +0.0178 [+0.0157, +0.0199] | -0.0064 | 16 |
| `mad` | 4 | 20 | exact | +0.0241 [+0.0222, +0.0261] | -0.0000 | 16 |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 4 | 20 | exact | +0.0001 [-0.0022, +0.0024] | -0.0240 | 16 |
| `v=2;i=0;A=ac2a63;B=8639e6b0;o=remad:23:a22fd1;o=-;o=-;w=2:rot:28;t=bs;M=1f1c1f1e.1f1e1f1e` | 4 | 20 | exact | +0.0060 [+0.0037, +0.0083] | -0.0181 | 16 |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4 | 20 | exact | -0.0013 [-0.0039, +0.0014] | -0.0254 | 16 |
| `v=2;i=0;A=bc6967;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/d5d9dbab;t=bs;M=3f3e3830.3f3e3830` | 4 | 20 | exact | -0.0017 [-0.0050, +0.0016] | -0.0259 | 16 |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4 | 20 | exact | +0.0022 [-0.0004, +0.0046] | -0.0220 | 16 |
| `v=2;i=0;A=bc6967;B=3b61b5bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4 | 20 | exact | +0.0015 [-0.0015, +0.0044] | -0.0227 | 16 |
| `v=1;i=0;A=558307;B=c42f28e6;o=flip:15:ffffffff;o=addsl:25;o=-;t=bs;M=3e3e3f3e` | 4 | 24 | beam 65536 | +0.0345 [+0.0315, +0.0374] | +0.0055 | nan |
| `v=1;i=0;A=9da893;B=90228d34;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 4 | 24 | beam 65536 | +0.0119 [+0.0051, +0.0183] | -0.0170 | nan |
| `mad` | 4 | 24 | beam 65536 | +0.0289 [+0.0250, +0.0325] | -0.0000 | nan |
| `v=1;i=0;A=d9ac93;B=d0228da4;o=-;o=-;o=-;t=bs;M=3f3c3f18` | 4 | 24 | beam 65536 | +0.0147 [+0.0100, +0.0195] | -0.0142 | nan |
| `v=2;i=0;A=bc2965;B=1361b7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4 | 24 | exact | +0.0302 [+0.0259, +0.0346] | -0.0024 | 256 |
| `v=2;i=0;A=bc6967;B=1361f7bf;o=remad:15:3f304e;o=-;o=-;w=2:madt:0:178a09/c5d99aa3;t=bs;M=3f3e3830.3f3e3830` | 4 | 24 | exact | +0.0286 [+0.0232, +0.0335] | -0.0040 | 256 |

L > 16 is NOT decode-identical as shipped (w277, #270): exl3i / ktqi read 16-bit states and the record has no L field -> needs the format's L field and kernel support.
