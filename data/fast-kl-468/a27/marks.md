# Step A on the 27B: does a pricing pass hold?


## At U (65 documents, 89863 tokens, KL a row 0.04871)

- **Half the sum / real KL, typical document 0.941 [0.919, 0.961]**; pooled 0.950 [0.908, 0.984]
- Damage by depth quarter 13.6 / 16.2 / 21.3 / 48.9 %; units with a negative sum 6 of 336; split halves (even / odd documents) 0.81
- Pass and reader on the same documents: KL ratio 0.934, correlation over documents 0.9981
- Known: 29 mixes, log KL of the typical document against the center, sd 0.0972 (pooled 0.1053)

| price | rank correlation, typical document | against pooled KL | linear | RMSE | after removing the mean | documents redrawn: rank correlation |
|---|---|---|---|---|---|---|
| loop price (decides) | 0.96 | 0.94 | 0.98 | 0.0355 | 0.0186 | [0.90, 0.98] |
| each matrix alone | 0.96 | 0.94 | 0.98 | 0.0356 | 0.0188 | [0.90, 0.98] |
| one sum a layer | 0.84 | 0.87 | 0.90 | 0.0521 | 0.0423 | [0.76, 0.87] |
| weights only | 0.09 | 0.16 | 0.03 | 0.0973 | 0.0972 | [0.03, 0.14] |

## At DW (52 documents, 84471 tokens, KL a row 0.03685)

- **Half the sum / real KL, typical document 0.946 [0.926, 0.967]**; pooled 0.959 [0.933, 0.981]
- Damage by depth quarter 23.2 / 21.3 / 27.9 / 27.6 %; units with a negative sum 10 of 336; split halves (even / odd documents) 0.89
- Pass and reader on the same documents: KL ratio 0.946, correlation over documents 0.9978
- Known: 29 mixes, log KL of the typical document against the center, sd 0.0174 (pooled 0.0135)

| price | rank correlation, typical document | against pooled KL | linear | RMSE | after removing the mean | documents redrawn: rank correlation |
|---|---|---|---|---|---|---|
| loop price (decides) | 0.74 | 0.82 | 0.75 | 0.0355 | 0.0123 | [0.31, 0.88] |
| each matrix alone | 0.74 | 0.83 | 0.75 | 0.0355 | 0.0123 | [0.31, 0.87] |
| one sum a layer | 0.14 | 0.16 | 0.10 | 0.0474 | 0.0244 | [-0.18, 0.47] |
| weights only | -0.03 | -0.24 | 0.05 | 0.0705 | 0.0365 | [-0.40, 0.33] |

## Marks

1. Sum rule 0.8-1.2 at both points, typical document: **pass** (U 0.941, DW 0.946)
2. Rank correlation at uniform >= 0.85 and above the old layer sums' 0.79: **pass** (0.96)
3. At DW, reported: 0.74, lower end 0.31

**GO by the committed rule**
