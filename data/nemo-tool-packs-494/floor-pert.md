## chunk-size reads (2048 and 1024 against the golden's 4096): the computation hardly changes, so these are not a noise floor
floor2048: mean KL 5.53e-11, largest token 0.0000, top-1 differs at 0 of 31730 tokens
floor1024: mean KL 1.77e-06, largest token 0.0054, top-1 differs at 1 of 31730 tokens

## KL a token (nats); pertA / pertB = the noise floor (0.1 % of 7 layers' expert weights moved one step)
| arm | documents | typical document (HL of per-document mean KL) [95 %] | pooled mean | median token | p99 | p99.9 | max | top-1 agreement |
|---|---|---|---|---|---|---|---|---|
| pertA all | 131 | 0.00197 [0.00172, 0.00223] | 0.00239 | 0.000071 | 0.0304 | 0.080 | 0.36 | 98.484 % |
| pertA judge1+2 | 81 | 0.00196 [0.00167, 0.00229] | 0.00241 | 0.000045 | 0.0311 | 0.082 | 0.36 | 98.538 % |
| pertA nemo-tools-fit1 | 50 | 0.00200 [0.00158, 0.00246] | 0.00235 | 0.000128 | 0.0289 | 0.077 | 0.20 | 98.394 % |
| pertA nemo-tools-judge1 | 50 | 0.00186 [0.00151, 0.00222] | 0.00226 | 0.000011 | 0.0318 | 0.080 | 0.36 | 98.642 % |
| pertA nemo-tools-judge2 | 31 | 0.00218 [0.00151, 0.00277] | 0.00264 | 0.000223 | 0.0307 | 0.086 | 0.21 | 98.367 % |
| pertB all | 131 | 0.00195 [0.00173, 0.00220] | 0.00238 | 0.000072 | 0.0313 | 0.083 | 0.27 | 98.506 % |
| pertB judge1+2 | 81 | 0.00189 [0.00162, 0.00218] | 0.00239 | 0.000048 | 0.0320 | 0.082 | 0.27 | 98.588 % |
| pertB nemo-tools-fit1 | 50 | 0.00203 [0.00165, 0.00243] | 0.00236 | 0.000131 | 0.0299 | 0.084 | 0.23 | 98.368 % |
| pertB nemo-tools-judge1 | 50 | 0.00176 [0.00144, 0.00209] | 0.00220 | 0.000010 | 0.0319 | 0.085 | 0.27 | 98.771 % |
| pertB nemo-tools-judge2 | 31 | 0.00218 [0.00165, 0.00285] | 0.00271 | 0.000225 | 0.0323 | 0.068 | 0.27 | 98.288 % |

## pertB against pertA
all: typical document +1.1 % [-4.0, +6.1], pooled -0.2 %, 63/131 lower, tail excess 0.39 %, sd of log ratios 0.36
judge1+2: typical document +0.3 % [-6.1, +6.8], pooled -0.6 %, 38/81 lower, tail excess 0.29 %, sd of log ratios 0.32
nemo-tools-fit1: typical document +2.7 % [-4.6, +12.9], pooled +0.4 %, 25/50 lower, tail excess 0.57 %, sd of log ratios 0.41
nemo-tools-judge1: typical document -0.3 % [-8.3, +7.8], pooled -2.8 %, 24/50 lower, tail excess 0.07 %, sd of log ratios 0.27
nemo-tools-judge2: typical document +0.9 % [-9.1, +13.0], pooled +2.6 %, 14/31 lower, tail excess 0.60 %, sd of log ratios 0.40
documents for a 95 % half-width of +-5 % from this spread: 217
documents for a 95 % half-width of +-3 % from this spread: 590

## by token class
| class | tokens | documents with one | pertA: mean / p99 / p99.9 / top-1 differs | pertB: mean / p99 / p99.9 / top-1 differs |
|---|---|---|---|---|
| first token | 103 | 103 | 0.00178 / 0.033 / 0.04 / 0 (0.0 %) | 0.00179 / 0.033 / 0.06 / 0 (0.0 %) |
| thinking | 16488 | 103 | 0.00300 / 0.031 / 0.08 / 335 (2.0 %) | 0.00296 / 0.030 / 0.07 / 340 (2.1 %) |
| call-or-answer | 161 | 131 | 0.00287 / 0.037 / 0.06 / 5 (3.1 %) | 0.00251 / 0.031 / 0.04 / 3 (1.9 %) |
| text | 6730 | 70 | 0.00271 / 0.038 / 0.09 / 101 (1.5 %) | 0.00278 / 0.039 / 0.10 / 95 (1.4 %) |
| function name | 286 | 91 | 0.00032 / 0.008 / 0.02 / 0 (0.0 %) | 0.00022 / 0.004 / 0.01 / 0 (0.0 %) |
| arguments | 7802 | 91 | 0.00091 / 0.019 / 0.07 / 38 (0.5 %) | 0.00092 / 0.019 / 0.06 / 35 (0.4 %) |
| another call or stop | 120 | 91 | 0.00032 / 0.009 / 0.01 / 2 (1.7 %) | 0.00040 / 0.009 / 0.02 / 1 (0.8 %) |
| end of a text answer | 40 | 40 | 0.00091 / 0.017 / 0.02 / 0 (0.0 %) | 0.00074 / 0.009 / 0.01 / 0 (0.0 %) |
| all | 31730 | 131 | 0.00239 / 0.030 / 0.08 / 481 (1.5 %) | 0.00238 / 0.031 / 0.08 / 474 (1.5 %) |
share of pertA's KL by class: first token 0 %, thinking 65 %, call-or-answer 1 %, text 24 %, function name 0 %, arguments 9 %, another call or stop 0 %, end of a text answer 0 %
share of pertB's KL by class: first token 0 %, thinking 65 %, call-or-answer 1 %, text 25 %, function name 0 %, arguments 9 %, another call or stop 0 %, end of a text answer 0 %
called=none: 40 documents, pertA 0.00324, pertB 0.00317
called=one: 75 documents, pertA 0.00185, pertB 0.00187
called=several: 16 documents, pertA 0.00235, pertB 0.00237
after_tool=False: 40 documents, pertA 0.00259, pertB 0.00264
after_tool=True: 91 documents, pertA 0.00224, pertB 0.00220
call-or-answer positions 161 | the model's own token there: a call 91
