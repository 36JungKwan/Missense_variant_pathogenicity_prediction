# T5 - subgroups in which the DNA branch changes the decision

Delta MCC = MCC(full) - MCC(no DNA branch); Delta log-loss = log-loss(no DNA) -
log-loss(full). Positive values mean the DNA branch helps. SD is over the five seeds.

## Stratum construction audit

| dataset    |    n |   window_reference_mismatch |   unknown_codon_position |   not_in_exon_model |   allele_orientation_inconsistent |   min_exon_boundary_distance |
|:-----------|-----:|----------------------------:|-------------------------:|--------------------:|----------------------------------:|-----------------------------:|
| Test       | 6095 |                           0 |                        0 |                   0 |                                 0 |                            4 |
| ClinVarHQ  |  703 |                           0 |                        0 |                   0 |                                 0 |                            4 |
| ProteinGym | 1472 |                         722 |                        0 |                   0 |                               722 |                            4 |
| UniProt    | 1333 |                           0 |                        0 |                   0 |                                 0 |                            4 |

## Test

| stratum_type       | stratum      |    n |   n_positive |   mcc_full |   mcc_nodna |   delta_mcc_mean |   delta_mcc_sd |   delta_logloss_mean | dna_helps_beyond_2sd   | dna_hurts_beyond_2sd   |
|:-------------------|:-------------|-----:|-------------:|-----------:|------------:|-----------------:|---------------:|---------------------:|:-----------------------|:-----------------------|
| allele_orientation | consistent   | 6095 |         1658 |     0.8372 |      0.8336 |           0.0036 |         0.0049 |              -0.003  | False                  | False                  |
| codon_position     | codon 1      | 2801 |          730 |     0.8494 |      0.8465 |           0.0029 |         0.0034 |              -0.0089 | False                  | False                  |
| codon_position     | codon 2      | 2863 |          790 |     0.8335 |      0.8273 |           0.0062 |         0.0117 |               0.0007 | False                  | False                  |
| codon_position     | codon 3      |  431 |          138 |     0.7942 |      0.8021 |          -0.0079 |         0.013  |               0.0114 | False                  | False                  |
| cpg_context        | CpG          | 2254 |          571 |     0.8205 |      0.823  |          -0.0025 |         0.0113 |              -0.0017 | False                  | False                  |
| cpg_context        | non-CpG      | 3841 |         1087 |     0.8463 |      0.8393 |           0.007  |         0.0043 |              -0.0037 | False                  | False                  |
| exon_boundary_bin  | 11-50 bp     | 2367 |          848 |     0.8526 |      0.8518 |           0.0008 |         0.0069 |              -0.0026 | False                  | False                  |
| exon_boundary_bin  | 4-10 bp      |  367 |          133 |     0.8638 |      0.8531 |           0.0107 |         0.0208 |               0.0022 | False                  | False                  |
| exon_boundary_bin  | >50 bp       | 3361 |          677 |     0.8061 |      0.8004 |           0.0057 |         0.0062 |              -0.0038 | False                  | False                  |
| gc_window          | 35-45%       | 1095 |          238 |     0.8205 |      0.8132 |           0.0074 |         0.0062 |              -0.0073 | False                  | False                  |
| gc_window          | 45-55%       | 1646 |          445 |     0.8483 |      0.8357 |           0.0126 |         0.0102 |               0.0011 | False                  | False                  |
| gc_window          | <35%         |  283 |           56 |     0.828  |      0.8044 |           0.0236 |         0.0457 |              -0.0049 | False                  | False                  |
| gc_window          | >55%         | 3071 |          919 |     0.8361 |      0.8396 |          -0.0036 |         0.0037 |              -0.0034 | False                  | False                  |
| substitution_type  | transition   | 4389 |          975 |     0.8413 |      0.8355 |           0.0058 |         0.0078 |              -0.0012 | False                  | False                  |
| substitution_type  | transversion | 1706 |          683 |     0.8166 |      0.8167 |          -0.0001 |         0.0139 |              -0.0075 | False                  | False                  |
| transcript_strand  | minus strand | 3107 |          981 |     0.8726 |      0.8654 |           0.0073 |         0.0049 |              -0.0003 | False                  | False                  |
| transcript_strand  | plus strand  | 2988 |          677 |     0.7883 |      0.7892 |          -0.0009 |         0.0123 |              -0.0058 | False                  | False                  |

## ClinVarHQ

| stratum_type       | stratum      |   n |   n_positive |   mcc_full |   mcc_nodna |   delta_mcc_mean |   delta_mcc_sd |   delta_logloss_mean | dna_helps_beyond_2sd   | dna_hurts_beyond_2sd   |
|:-------------------|:-------------|----:|-------------:|-----------:|------------:|-----------------:|---------------:|---------------------:|:-----------------------|:-----------------------|
| allele_orientation | consistent   | 703 |          348 |     0.8811 |      0.8748 |           0.0062 |         0.018  |               0.0064 | False                  | False                  |
| codon_position     | codon 1      | 310 |          155 |     0.9093 |      0.9038 |           0.0055 |         0.0226 |               0.0079 | False                  | False                  |
| codon_position     | codon 2      | 340 |          169 |     0.8669 |      0.8572 |           0.0097 |         0.0212 |               0.0037 | False                  | False                  |
| codon_position     | codon 3      |  53 |           24 |     0.8086 |      0.8221 |          -0.0135 |         0.0449 |               0.0159 | False                  | False                  |
| cpg_context        | CpG          | 315 |          173 |     0.8481 |      0.8518 |          -0.0037 |         0.0329 |               0.0035 | False                  | False                  |
| cpg_context        | non-CpG      | 388 |          175 |     0.9071 |      0.892  |           0.0151 |         0.0196 |               0.0088 | False                  | False                  |
| exon_boundary_bin  | 11-50 bp     | 321 |          185 |     0.8978 |      0.8865 |           0.0113 |         0.0188 |               0.0151 | False                  | False                  |
| exon_boundary_bin  | 4-10 bp      |  37 |           23 |     0.8462 |      0.8203 |           0.026  |         0.0355 |               0.0171 | False                  | False                  |
| exon_boundary_bin  | >50 bp       | 345 |          140 |     0.8612 |      0.8614 |          -0.0001 |         0.023  |              -0.0027 | False                  | False                  |
| gc_window          | 35-45%       | 100 |           23 |     0.8828 |      0.8882 |          -0.0054 |         0.023  |              -0.0055 | False                  | False                  |
| gc_window          | 45-55%       | 170 |           95 |     0.8409 |      0.8239 |           0.017  |         0.0339 |               0.0284 | False                  | False                  |
| gc_window          | <35%         |  26 |            9 |     0.9832 |      0.9166 |           0.0667 |         0.0923 |               0.0337 | False                  | False                  |
| gc_window          | >55%         | 407 |          221 |     0.8847 |      0.8849 |          -0.0002 |         0.0179 |              -0.0015 | False                  | False                  |
| substitution_type  | transition   | 489 |          240 |     0.8784 |      0.8703 |           0.0081 |         0.022  |               0.0043 | False                  | False                  |
| substitution_type  | transversion | 214 |          108 |     0.8875 |      0.8855 |           0.0019 |         0.0249 |               0.0113 | False                  | False                  |
| transcript_strand  | minus strand | 352 |          180 |     0.9438 |      0.936  |           0.0077 |         0.0184 |               0.0014 | False                  | False                  |
| transcript_strand  | plus strand  | 351 |          168 |     0.8191 |      0.8141 |           0.005  |         0.0295 |               0.0115 | False                  | False                  |

## ProteinGym

| stratum_type       | stratum      |    n |   n_positive |   mcc_full |   mcc_nodna |   delta_mcc_mean |   delta_mcc_sd |   delta_logloss_mean | dna_helps_beyond_2sd   | dna_hurts_beyond_2sd   |
|:-------------------|:-------------|-----:|-------------:|-----------:|------------:|-----------------:|---------------:|---------------------:|:-----------------------|:-----------------------|
| allele_orientation | consistent   |  750 |          363 |     0.7428 |      0.7457 |          -0.0029 |         0.0267 |              -0.0033 | False                  | False                  |
| allele_orientation | inconsistent |  722 |          309 |     0.6537 |      0.664  |          -0.0103 |         0.0322 |              -0.1013 | False                  | False                  |
| codon_position     | codon 1      |  625 |          252 |     0.7006 |      0.7041 |          -0.0035 |         0.0092 |              -0.0612 | False                  | False                  |
| codon_position     | codon 2      |  836 |          412 |     0.6638 |      0.6754 |          -0.0116 |         0.0105 |              -0.0456 | False                  | False                  |
| codon_position     | codon 3      |   11 |            8 |     0.7822 |      0.7822 |           0      |         0      |               0.0691 | False                  | False                  |
| cpg_context        | CpG          |  438 |          214 |     0.6555 |      0.6716 |          -0.0161 |         0.0091 |              -0.0348 | False                  | False                  |
| cpg_context        | non-CpG      | 1034 |          458 |     0.6928 |      0.6973 |          -0.0045 |         0.0112 |              -0.0584 | False                  | False                  |
| exon_boundary_bin  | 11-50 bp     |  631 |          347 |     0.6433 |      0.6447 |          -0.0014 |         0.0195 |              -0.0533 | False                  | False                  |
| exon_boundary_bin  | 4-10 bp      |   89 |           49 |     0.773  |      0.7824 |          -0.0094 |         0.05   |              -0.0246 | False                  | False                  |
| exon_boundary_bin  | >50 bp       |  752 |          276 |     0.6794 |      0.6931 |          -0.0137 |         0.0171 |              -0.053  | False                  | False                  |
| gc_window          | 35-45%       |  236 |           88 |     0.5973 |      0.5973 |          -0      |         0.0307 |              -0.0703 | False                  | False                  |
| gc_window          | 45-55%       |  375 |          185 |     0.6402 |      0.6517 |          -0.0115 |         0.0068 |              -0.0564 | False                  | False                  |
| gc_window          | <35%         |   62 |           23 |     0.7367 |      0.7241 |           0.0126 |         0.0474 |              -0.0624 | False                  | False                  |
| gc_window          | >55%         |  799 |          376 |     0.7182 |      0.7293 |          -0.0111 |         0.0167 |              -0.0426 | False                  | False                  |
| substitution_type  | transition   | 1121 |          471 |     0.6909 |      0.694  |          -0.0031 |         0.0136 |              -0.0519 | False                  | False                  |
| substitution_type  | transversion |  351 |          201 |     0.6425 |      0.6679 |          -0.0255 |         0.0353 |              -0.0496 | False                  | False                  |
| transcript_strand  | minus strand |  722 |          309 |     0.6537 |      0.664  |          -0.0103 |         0.0322 |              -0.1013 | False                  | False                  |
| transcript_strand  | plus strand  |  750 |          363 |     0.7428 |      0.7457 |          -0.0029 |         0.0267 |              -0.0033 | False                  | False                  |

## UniProt

| stratum_type       | stratum      |    n |   n_positive |   mcc_full |   mcc_nodna |   delta_mcc_mean |   delta_mcc_sd |   delta_logloss_mean | dna_helps_beyond_2sd   | dna_hurts_beyond_2sd   |
|:-------------------|:-------------|-----:|-------------:|-----------:|------------:|-----------------:|---------------:|---------------------:|:-----------------------|:-----------------------|
| allele_orientation | consistent   | 1333 |          664 |     0.5349 |      0.5429 |          -0.008  |         0.0191 |              -0.0594 | False                  | False                  |
| codon_position     | codon 1      |  574 |          288 |     0.5987 |      0.6052 |          -0.0065 |         0.0217 |              -0.0511 | False                  | False                  |
| codon_position     | codon 2      |  683 |          335 |     0.5049 |      0.5144 |          -0.0095 |         0.0235 |              -0.0704 | False                  | False                  |
| codon_position     | codon 3      |   76 |           41 |     0.3456 |      0.3518 |          -0.0063 |         0.0662 |              -0.0242 | False                  | False                  |
| cpg_context        | CpG          |  468 |          261 |     0.5659 |      0.5834 |          -0.0175 |         0.0417 |              -0.0288 | False                  | False                  |
| cpg_context        | non-CpG      |  865 |          403 |     0.5217 |      0.5215 |           0.0001 |         0.0113 |              -0.076  | False                  | False                  |
| exon_boundary_bin  | 11-50 bp     |  583 |          323 |     0.5436 |      0.5525 |          -0.0089 |         0.0254 |              -0.0602 | False                  | False                  |
| exon_boundary_bin  | 4-10 bp      |   97 |           53 |     0.4983 |      0.4832 |           0.0151 |         0.0371 |              -0.0503 | False                  | False                  |
| exon_boundary_bin  | >50 bp       |  653 |          288 |     0.5195 |      0.531  |          -0.0116 |         0.0141 |              -0.0601 | False                  | False                  |
| gc_window          | 35-45%       |  188 |           80 |     0.5112 |      0.5064 |           0.0048 |         0.0384 |              -0.0986 | False                  | False                  |
| gc_window          | 45-55%       |  393 |          204 |     0.5417 |      0.5521 |          -0.0104 |         0.0165 |              -0.0549 | False                  | False                  |
| gc_window          | <35%         |   50 |           20 |     0.4197 |      0.4179 |           0.0019 |         0.0694 |              -0.1037 | False                  | False                  |
| gc_window          | >55%         |  702 |          360 |     0.5511 |      0.5611 |          -0.01   |         0.0258 |              -0.0483 | False                  | False                  |
| substitution_type  | transition   |  747 |          415 |     0.5374 |      0.5516 |          -0.0142 |         0.0237 |              -0.0469 | False                  | False                  |
| substitution_type  | transversion |  586 |          249 |     0.5288 |      0.527  |           0.0018 |         0.0122 |              -0.0755 | False                  | False                  |
| transcript_strand  | minus strand |  723 |          371 |     0.5705 |      0.5797 |          -0.0092 |         0.0147 |              -0.0604 | False                  | False                  |
| transcript_strand  | plus strand  |  610 |          293 |     0.4912 |      0.4979 |          -0.0067 |         0.0307 |              -0.0583 | False                  | False                  |
