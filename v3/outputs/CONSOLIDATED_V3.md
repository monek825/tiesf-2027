# V3 consolidated comparison (EXPLORATORY: test period 2025-26 already seen in V1/V2)

Cells: JKT \| KRW. Units: PM2.5 µg/m³, Tw °C. Surge = rise over h larger than the P90 of positive rises in that fold's training labels. Hazard = fixed absolute level. Compound = PM2.5 surge AND Tw surge at the same origin; a compound event counts as detected only if both surges are forecast. PM inconsistency = pooled % of controlled-perturbation cases moving against physics (rain +2/+5 mm/h, wind ×1.5, BLH ×1.5, inversion +1 K). Tw thermo inconsistency = % of forecasts with Td>T, Tw>T, Tw<Td (tol 0.05 K) or |Tw−f(T,Td)|>0.5 K.

|   h | training   | model                      | PM MAE all   | PM surge MAE   | PM surge missed %   | PM surge false alarms (n)   | PM ≥125.5 MAE   | PM ≥125.5 missed %   | Tw MAE all   | Tw surge MAE   | Tw surge missed %   | Tw surge false alarms (n)   | Tw ≥26 °C missed %   | Compound PM MAE   | Compound Tw MAE   | Compound missed %   | Compound false alarms (n)   | PM inconsistency %           | Tw thermo inconsistency %      |
|----:|:-----------|:---------------------------|:-------------|:---------------|:--------------------|:----------------------------|:----------------|:---------------------|:-------------|:---------------|:--------------------|:----------------------------|:---------------------|:------------------|:------------------|:--------------------|:----------------------------|:-----------------------------|:-------------------------------|
|  12 | std        | Conventional ML            | 13.8 \| 20.0 | 37.9 \| 34.9   | 98.9 \| 46.5        | 25 \| 910                   | 60.0 \| 35.2    | 100.0 \| 45.3        | 0.46 \| 0.47 | 0.73 \| 0.71   | 75.9 \| 74.0        | 103 \| 144                  | 88.4 \| 93.3         | 50.5 \| 19.2      | 0.11 \| 0.74      | 100.0 \| 100.0      | 0 \| 1                      | 1.9 \| 0.5                   | 1.52 \| 4.69                   |
|  12 | std        | PGML physics features (V2) | 13.8 \| 19.8 | 37.4 \| 36.7   | 98.7 \| 50.4        | 28 \| 849                   | 58.7 \| 36.7    | 100.0 \| 48.9        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 3.1 \| 1.8                   | –                              |
|  12 | std        | PGML partial monotone (V2) | 13.7 \| 19.7 | 37.5 \| 36.1   | 99.2 \| 48.4        | 25 \| 881                   | 58.9 \| 36.2    | 100.0 \| 47.6        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 2.5 \| 0.5                   | –                              |
|  12 | std        | PGML hard-constrained (V3) | 13.8 \| 19.8 | 37.3 \| 36.1   | 96.6 \| 50.4        | 50 \| 844                   | 58.8 \| 36.3    | 100.0 \| 47.1        | 0.49 \| 0.51 | 0.72 \| 0.76   | 75.4 \| 73.1        | 158 \| 270                  | 79.0 \| 82.6         | 53.7 \| 16.1      | 0.27 \| 0.82      | 100.0 \| 100.0      | 0 \| 2                      | 0.0 \| 0.0 (by construction) | 0.00 \| 0.00 (by construction) |
|  12 | wext       | Conventional ML            | 14.9 \| 21.5 | 27.5 \| 28.0   | 82.1 \| 26.2        | 307 \| 1686                 | 47.7 \| 28.0    | 100.0 \| 30.0        | 0.47 \| 0.47 | 0.64 \| 0.58   | 68.4 \| 59.9        | 160 \| 276                  | 68.1 \| 72.8         | 42.1 \| 3.1       | 0.08 \| 0.43      | 100.0 \| 100.0      | 0 \| 4                      | 0.8 \| 0.7                   | 3.55 \| 5.04                   |
|  12 | wext       | PGML physics features (V2) | 14.8 \| 21.4 | 27.8 \| 27.9   | 83.6 \| 27.1        | 309 \| 1723                 | 47.2 \| 27.5    | 100.0 \| 25.1        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 1.8 \| 0.7                   | –                              |
|  12 | wext       | PGML partial monotone (V2) | 14.8 \| 21.4 | 28.0 \| 28.1   | 84.0 \| 27.9        | 310 \| 1685                 | 47.8 \| 27.7    | 100.0 \| 26.3        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 1.3 \| 0.6                   | –                              |
|  12 | wext       | PGML hard-constrained (V3) | 14.8 \| 21.4 | 27.8 \| 27.6   | 82.4 \| 25.4        | 321 \| 1748                 | 47.1 \| 27.3    | 100.0 \| 25.3        | 0.49 \| 0.53 | 0.69 \| 0.66   | 70.6 \| 59.6        | 193 \| 433                  | 65.2 \| 64.5         | 35.7 \| 4.5       | 0.35 \| 0.38      | 100.0 \| 100.0      | 0 \| 5                      | 0.0 \| 0.0 (by construction) | 0.00 \| 0.00 (by construction) |
|  24 | std        | Conventional ML            | 14.3 \| 20.1 | 42.0 \| 48.9   | 100.0 \| 89.7       | 7 \| 85                     | 60.4 \| 39.5    | 100.0 \| 60.1        | 0.49 \| 0.50 | 0.98 \| 0.97   | 86.2 \| 85.9        | 130 \| 99                   | 96.9 \| 96.5         | 43.5 \| 58.1      | 1.14 \| 1.06      | 100.0 \| 99.1       | 0 \| 4                      | 5.2 \| 1.1                   | 1.87 \| 2.73                   |
|  24 | std        | PGML physics features (V2) | 14.3 \| 20.1 | 42.1 \| 48.2   | 100.0 \| 89.8       | 0 \| 106                    | 60.6 \| 38.4    | 100.0 \| 55.8        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 8.0 \| 2.8                   | –                              |
|  24 | std        | PGML partial monotone (V2) | 14.3 \| 20.0 | 41.9 \| 47.4   | 99.9 \| 88.9        | 0 \| 96                     | 60.5 \| 37.1    | 100.0 \| 52.2        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 7.5 \| 2.2                   | –                              |
|  24 | std        | PGML hard-constrained (V3) | 14.3 \| 20.1 | 42.2 \| 48.8   | 99.9 \| 91.5        | 2 \| 73                     | 60.4 \| 39.2    | 100.0 \| 57.0        | 0.51 \| 0.53 | 0.91 \| 0.86   | 80.5 \| 77.7        | 281 \| 249                  | 87.5 \| 79.8         | 43.7 \| 57.6      | 1.05 \| 1.01      | 100.0 \| 100.0      | 0 \| 2                      | 0.0 \| 0.0 (by construction) | 0.00 \| 0.00 (by construction) |
|  24 | wext       | Conventional ML            | 15.9 \| 21.3 | 35.2 \| 38.7   | 98.1 \| 74.0        | 35 \| 384                   | 51.2 \| 30.6    | 100.0 \| 33.3        | 0.49 \| 0.51 | 0.90 \| 0.88   | 85.6 \| 83.6        | 143 \| 129                  | 74.7 \| 78.2         | 36.0 \| 45.4      | 1.05 \| 1.01      | 100.0 \| 94.6       | 1 \| 18                     | 0.9 \| 0.6                   | 3.39 \| 6.40                   |
|  24 | wext       | PGML physics features (V2) | 15.9 \| 21.2 | 34.5 \| 37.7   | 97.5 \| 69.6        | 46 \| 483                   | 50.2 \| 29.7    | 100.0 \| 31.3        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 5.7 \| 1.1                   | –                              |
|  24 | wext       | PGML partial monotone (V2) | 16.0 \| 21.3 | 34.7 \| 38.4   | 98.1 \| 71.3        | 32 \| 413                   | 50.2 \| 30.3    | 100.0 \| 33.3        | –            | –              | –                   | –                           | –                    | –                 | –                 | –                   | –                           | 3.4 \| 0.6                   | –                              |
|  24 | wext       | PGML hard-constrained (V3) | 15.6 \| 21.1 | 35.0 \| 37.3   | 97.0 \| 69.8        | 56 \| 485                   | 51.2 \| 29.2    | 100.0 \| 30.1        | 0.53 \| 0.54 | 0.86 \| 0.87   | 74.8 \| 77.3        | 403 \| 313                  | 60.9 \| 67.3         | 35.4 \| 44.2      | 1.05 \| 0.99      | 100.0 \| 95.5       | 0 \| 7                      | 0.0 \| 0.0 (by construction) | 0.00 \| 0.00 (by construction) |

## Persistence reference

| target   | site   |   horizon |       mae |
|:---------|:-------|----------:|----------:|
| PM2.5    | JKT    |        12 | 27.1658   |
| PM2.5    | JKT    |        24 | 16.3213   |
| PM2.5    | KRW    |        12 | 68.3237   |
| PM2.5    | KRW    |        24 | 23.5957   |
| Tw       | JKT    |        12 |  1.01676  |
| Tw       | JKT    |        24 |  0.550053 |
| Tw       | KRW    |        12 |  1.02906  |
| Tw       | KRW    |        24 |  0.559454 |

## Paired 7-day block bootstrap, PGML-hard minus CONV (95% CI; negative = PGML better)

| target           | metric            | comparison           | site   |   horizon | objective   |     n |    diff |   ci95_lo |   ci95_hi | significant   |
|:-----------------|:------------------|:---------------------|:-------|----------:|:------------|------:|--------:|----------:|----------:|:--------------|
| PM2.5            | overall_mae       | PGML-hard minus CONV | JKT    |        12 | std         | 17052 |  -0.015 |    -0.114 |     0.087 | False         |
| PM2.5            | surge_mae         | PGML-hard minus CONV | JKT    |        12 | std         |   899 |  -0.587 |    -1.289 |     0.112 | False         |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | JKT    |        12 | std         |   899 |  -2.336 |    -3.944 |    -0.796 | True          |
| PM2.5            | overall_mae       | PGML-hard minus CONV | JKT    |        12 | wext        | 17052 |  -0.065 |    -0.203 |     0.069 | False         |
| PM2.5            | surge_mae         | PGML-hard minus CONV | JKT    |        12 | wext        |   899 |   0.363 |    -0.295 |     1.001 | False         |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | JKT    |        12 | wext        |   899 |   0.334 |    -2.452 |     2.767 | False         |
| PM2.5            | overall_mae       | PGML-hard minus CONV | JKT    |        24 | std         | 17040 |  -0.041 |    -0.159 |     0.079 | False         |
| PM2.5            | surge_mae         | PGML-hard minus CONV | JKT    |        24 | std         |   803 |   0.147 |    -0.345 |     0.687 | False         |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | JKT    |        24 | std         |   803 |  -0.125 |    -0.424 |     0     | False         |
| PM2.5            | overall_mae       | PGML-hard minus CONV | JKT    |        24 | wext        | 17040 |  -0.313 |    -0.448 |    -0.189 | True          |
| PM2.5            | surge_mae         | PGML-hard minus CONV | JKT    |        24 | wext        |   803 |  -0.173 |    -0.66  |     0.328 | False         |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | JKT    |        24 | wext        |   803 |  -1.121 |    -2.461 |    -0.111 | True          |
| PM2.5            | overall_mae       | PGML-hard minus CONV | KRW    |        12 | std         | 17052 |  -0.156 |    -0.346 |     0.041 | False         |
| PM2.5            | surge_mae         | PGML-hard minus CONV | KRW    |        12 | std         |  2832 |   1.182 |     0.574 |     1.779 | True          |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | KRW    |        12 | std         |  2832 |   3.849 |     1.742 |     5.923 | True          |
| PM2.5            | overall_mae       | PGML-hard minus CONV | KRW    |        12 | wext        | 17052 |  -0.056 |    -0.195 |     0.101 | False         |
| PM2.5            | surge_mae         | PGML-hard minus CONV | KRW    |        12 | wext        |  2832 |  -0.435 |    -1.028 |     0.104 | False         |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | KRW    |        12 | wext        |  2832 |  -0.812 |    -2.339 |     0.626 | False         |
| PM2.5            | overall_mae       | PGML-hard minus CONV | KRW    |        24 | std         | 17040 |  -0.032 |    -0.162 |     0.1   | False         |
| PM2.5            | surge_mae         | PGML-hard minus CONV | KRW    |        24 | std         |  1645 |  -0.128 |    -0.755 |     0.477 | False         |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | KRW    |        24 | std         |  1645 |   1.763 |     0.12  |     3.508 | True          |
| PM2.5            | overall_mae       | PGML-hard minus CONV | KRW    |        24 | wext        | 17040 |  -0.2   |    -0.373 |    -0.037 | True          |
| PM2.5            | surge_mae         | PGML-hard minus CONV | KRW    |        24 | wext        |  1645 |  -1.425 |    -2.13  |    -0.713 | True          |
| PM2.5            | surge_miss_pct    | PGML-hard minus CONV | KRW    |        24 | wext        |  1645 |  -4.195 |    -6.579 |    -2.032 | True          |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | JKT    |        12 | std         | 17052 |  -0.051 |    -0.152 |     0.047 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | JKT    |        12 | std         |   899 |  -0.514 |    -0.904 |    -0.073 | True          |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | JKT    |        12 | std         |   899 |  -0.222 |    -1.211 |     0.644 | False         |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | JKT    |        12 | wext        | 17052 |  -0.088 |    -0.22  |     0.045 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | JKT    |        12 | wext        |   899 |   0.29  |    -0.295 |     0.88  | False         |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | JKT    |        12 | wext        |   899 |   1.557 |    -0.953 |     4.201 | False         |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | JKT    |        24 | std         | 17040 |  -0.019 |    -0.11  |     0.072 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | JKT    |        24 | std         |   803 |   0.117 |    -0.35  |     0.547 | False         |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | JKT    |        24 | std         |   803 |   0     |     0     |     0     | False         |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | JKT    |        24 | wext        | 17040 |   0.019 |    -0.095 |     0.134 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | JKT    |        24 | wext        |   803 |  -0.745 |    -1.136 |    -0.346 | True          |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | JKT    |        24 | wext        |   803 |  -0.623 |    -1.762 |     0.236 | False         |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | KRW    |        12 | std         | 17052 |  -0.131 |    -0.353 |     0.073 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | KRW    |        12 | std         |  2832 |   1.745 |     1.072 |     2.399 | True          |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | KRW    |        12 | std         |  2832 |   3.849 |     1.685 |     5.896 | True          |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | KRW    |        12 | wext        | 17052 |  -0.039 |    -0.227 |     0.151 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | KRW    |        12 | wext        |  2832 |  -0.147 |    -0.892 |     0.537 | False         |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | KRW    |        12 | wext        |  2832 |   0.883 |    -1.064 |     2.882 | False         |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | KRW    |        24 | std         | 17040 |  -0.026 |    -0.154 |     0.098 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | KRW    |        24 | std         |  1645 |  -0.682 |    -1.45  |     0.051 | False         |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | KRW    |        24 | std         |  1645 |   0.122 |    -1.724 |     1.767 | False         |
| PM2.5 (features) | overall_mae       | PGML-hard minus CONV | KRW    |        24 | wext        | 17040 |  -0.085 |    -0.282 |     0.103 | False         |
| PM2.5 (features) | surge_mae         | PGML-hard minus CONV | KRW    |        24 | wext        |  1645 |  -1.075 |    -2.075 |    -0.1   | True          |
| PM2.5 (features) | surge_miss_pct    | PGML-hard minus CONV | KRW    |        24 | wext        |  1645 |  -4.377 |    -7.36  |    -1.4   | True          |
| Tw               | overall_mae       | PGML-hard minus CONV | JKT    |        12 | std         | 17052 |   0.029 |     0.02  |     0.038 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | JKT    |        12 | std         |   374 |  -0.008 |    -0.063 |     0.044 | False         |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | JKT    |        12 | std         |   374 |  -0.535 |    -5.928 |     4.099 | False         |
| Tw               | overall_mae       | PGML-hard minus CONV | JKT    |        12 | wext        | 17052 |   0.029 |     0.022 |     0.036 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | JKT    |        12 | wext        |   374 |   0.056 |    -0.003 |     0.109 | False         |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | JKT    |        12 | wext        |   374 |   2.139 |    -3.395 |     7.959 | False         |
| Tw               | overall_mae       | PGML-hard minus CONV | JKT    |        24 | std         | 17040 |   0.023 |     0.014 |     0.033 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | JKT    |        24 | std         |   783 |  -0.075 |    -0.117 |    -0.033 | True          |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | JKT    |        24 | std         |   783 |  -5.747 |    -9.751 |    -1.587 | True          |
| Tw               | overall_mae       | PGML-hard minus CONV | JKT    |        24 | wext        | 17040 |   0.036 |     0.025 |     0.047 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | JKT    |        24 | wext        |   783 |  -0.047 |    -0.095 |     0     | False         |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | JKT    |        24 | wext        |   783 | -10.728 |   -14.897 |    -6.757 | True          |
| Tw               | overall_mae       | PGML-hard minus CONV | KRW    |        12 | std         | 17052 |   0.041 |     0.028 |     0.055 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | KRW    |        12 | std         |   539 |   0.053 |    -0.015 |     0.116 | False         |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | KRW    |        12 | std         |   539 |  -0.928 |    -6.616 |     4.643 | False         |
| Tw               | overall_mae       | PGML-hard minus CONV | KRW    |        12 | wext        | 17052 |   0.051 |     0.041 |     0.063 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | KRW    |        12 | wext        |   539 |   0.084 |     0.022 |     0.149 | True          |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | KRW    |        12 | wext        |   539 |  -0.371 |    -6.392 |     5.634 | False         |
| Tw               | overall_mae       | PGML-hard minus CONV | KRW    |        24 | std         | 17040 |   0.037 |     0.026 |     0.048 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | KRW    |        24 | std         |   696 |  -0.108 |    -0.168 |    -0.056 | True          |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | KRW    |        24 | std         |   696 |  -8.19  |   -14.079 |    -2.601 | True          |
| Tw               | overall_mae       | PGML-hard minus CONV | KRW    |        24 | wext        | 17040 |   0.039 |     0.025 |     0.053 | True          |
| Tw               | surge_mae         | PGML-hard minus CONV | KRW    |        24 | wext        |   696 |  -0.016 |    -0.078 |     0.042 | False         |
| Tw               | surge_miss_pct    | PGML-hard minus CONV | KRW    |        24 | wext        |   696 |  -6.322 |   -13.466 |     0.547 | False         |
| Compound         | compound_miss_pct | PGML-hard minus CONV | JKT    |        24 | std         |    90 |   0     |     0     |     0     | False         |
| Compound         | compound_miss_pct | PGML-hard minus CONV | JKT    |        24 | wext        |    90 |   0     |     0     |     0     | False         |
| Compound         | compound_miss_pct | PGML-hard minus CONV | KRW    |        24 | std         |   111 |   0.901 |     0     |     2.899 | False         |
| Compound         | compound_miss_pct | PGML-hard minus CONV | KRW    |        24 | wext        |   111 |   0.901 |    -2.175 |     4.098 | False         |

## Number of observed compound events (small n: rates at h=12 rest on ONE event per site)

| site   |   horizon |   compound_n |
|:-------|----------:|-------------:|
| JKT    |        12 |            1 |
| JKT    |        24 |           90 |
| KRW    |        12 |            1 |
| KRW    |        24 |          111 |

## Observed PM2.5 rises with ≥2 mm rain before target (NOT counted as violations)

17164 cases; 91% coincide with at least one mechanism that can raise PM2.5 despite rain (upwind > local, stagnation, shallow BL, RH ≥ 95 %, sea breeze). Stagnation (U < 3.2 m/s) alone covers 87%, so this is a weak, descriptive attribution, not proof of mechanism.
