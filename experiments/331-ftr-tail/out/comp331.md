| training rows | docs | gen rows | share |
|---|---|---|---|
| all | 1857 | 2550298 | 100.00 % |
| text (non-chat) | 1339 | 1819407 | 71.34 % |
| agent traces | 62 | 355741 | 13.95 % |
| chat-format, not traces | 456 | 375150 | 14.71 % |
|   wildchat | 135 | 78346 | 3.07 % |
|   oasst2 | 0 | 0 | 0.00 % |
|   >= 3 scored turns | 91 | 63229 | 2.48 % |
|   >= 5 scored turns | 23 | 13799 | 0.54 % |
|   >= 5 scored turns, teacher NLL >= 0.6 | 0 | 0 | 0.00 % |

- chat (not traces) rows past token 2048: 133041 (5.22 % of all rows)
- wildchat training docs: teacher NLL per doc p10 / p50 / p90 = 0.13, 0.21, 1.20; scored turns max 15

| F-CX A doc | scored rows | scored turns | rows past 2048 | teacher NLL | teacher entropy | chat training docs with >= as many turns and NLL >= 0.6 |
|---|---|---|---|---|---|---|
| f314-cx-0033 (bad) | 4105 | 5 | 57 % | 2.20 | 0.79 | 0 |
| f314-cx-0037 (bad) | 4623 | 6 | 62 % | 0.94 | 0.62 | 0 |
| f314-cx-0046 (bad) | 1734 | 6 | 58 % | 0.63 | 0.50 | 0 |
| f314-cx-0049 (bad) | 2310 | 8 | 40 % | 1.17 | 0.78 | 0 |
| f314-cx-0054 | 3066 | 10 | 38 % | 0.99 | 0.90 | 0 |
| f314-cx-0055 | 2354 | 6 | 45 % | 0.91 | 0.74 | 0 |
