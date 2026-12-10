| arms | n | CX A guard fired: all docs | without the 4 | without the 6 | XC A guard fired |
|---|---|---|---|---|---|
| FTR rq | 70 | 55 | 25 | 11 | 0 |
| FTR dense | 71 | 54 | 28 | 12 | 0 |
| ctl (bf16 window, untrained) | 8 | 4 | 4 | 4 | 0 |
| plain re-encode (mix2.50 on-s1 / off-s0 / off-s1) | 3 | 2 | 2 | 2 | 2 |
- w323/mix2.50-on-s1 cxA: fired True ['excess mass beyond 1.5x = 0.89 % > 0.5 %', '8 documents above 2.0x (> 1)', '8 documents above 1.5x (> 2)']
- w323/mix2.50-on-s1 xcA: fired True ['excess mass beyond 1.5x = 0.55 % > 0.5 %', '4 documents above 2.0x (> 1)', '6 documents above 1.5x (> 2)']
- w323/mix2.50-off-s0 cxA: fired False []
- w323/mix2.50-off-s0 xcA: fired False []
- w323/mix2.50-off-s1 cxA: fired True ['excess mass beyond 1.5x = 0.71 % > 0.5 %', '7 documents above 2.0x (> 1)', '9 documents above 1.5x (> 2)']
- w323/mix2.50-off-s1 xcA: fired True ['4 documents above 2.0x (> 1)', '5 documents above 1.5x (> 2)']
