# w316 FTR family screen: reads (half A of F-CX / F-XC; B never read)

HL = Hodges-Lehmann ratio of per-document KL ratios (B / A, < 1 = B better), 90 % document-bootstrap CI; A = the shipped 2.50, B = the arm. RoM = ratio of means. gt1.5 / gt2 = documents more than 1.5x / 2x worse than shipped. Guard = #274 tail guard.

| arm | tensors | K | pool | docs | HL rq / base [90 % CI] | RoM | gt1.5 / gt2 | guard | HL dense / base | HL rq / dense |
|---|---|---|---|---|---|---|---|---|---|---|
| down44 | 44.mlp.down_proj |  | cxA | 150 | **0.9787** [0.9728, 0.9838] | 1.0036 | 10 / 7 | FIRED | 0.9755 | 1.0029 |
| down44 | 44.mlp.down_proj |  | xcA | 152 | **0.9645** [0.9556, 0.9703] | 0.9675 | 0 / 0 | ok | 0.9595 | 1.0044 |
| down44 | | | **label** | | **pass-but-guard** | | | | | |

## Ranking by the F-CX A HL ratio (rq / base; lower = bigger gain)

| rank | arm | F-CX A HL | F-XC A HL | label |
|---|---|---|---|---|
| 1 | down44 | 0.9787 [0.9728, 0.9838] | 0.9645 | pass-but-guard |
