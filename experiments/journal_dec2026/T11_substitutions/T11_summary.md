# T11 - substitution grid, matrix correlation and case studies

## Spearman correlation of grid statistics with substitution matrices

Cells with at least 10 variants; 95% CI from a 2000-draw gene-clustered bootstrap.

| statistic        | reference   |   n_cells |     rho |   ci_low |   ci_high |   n_bootstrap |
|:-----------------|:------------|----------:|--------:|---------:|----------:|--------------:|
| mean_probability | blosum62    |       136 | -0.6407 |  -0.6815 |   -0.5248 |          2000 |
| mean_probability | grantham    |       136 |  0.6215 |   0.5052 |    0.6695 |          2000 |
| error_rate       | blosum62    |       136 | -0.0514 |  -0.1799 |    0.0815 |          2000 |
| error_rate       | grantham    |       136 | -0.0622 |  -0.1653 |    0.0863 |          2000 |
| label_rate       | blosum62    |       136 | -0.6545 |  -0.6773 |   -0.5045 |          2000 |
| label_rate       | grantham    |       136 |  0.6341 |   0.485  |    0.6688 |          2000 |

## Ten substitutions with the highest error rate (pooled, n >= 20)

| ref_aa   | alt_aa   |   n |   n_genes |   label_rate |   mean_probability |   error_rate |   blosum62 |   grantham |
|:---------|:---------|----:|----------:|-------------:|-------------------:|-------------:|-----------:|-----------:|
| N        | I        |  20 |        16 |       0.65   |             0.6461 |       0.4    |         -3 |   148.914  |
| P        | H        |  23 |        15 |       0.3478 |             0.4812 |       0.3043 |         -2 |    76.2771 |
| P        | A        |  40 |        31 |       0.25   |             0.3502 |       0.25   |         -1 |    26.8743 |
| T        | P        |  36 |        22 |       0.5556 |             0.7116 |       0.25   |         -1 |    37.5636 |
| Q        | P        |  25 |        23 |       0.32   |             0.3945 |       0.24   |         -1 |    75.1359 |
| R        | P        |  79 |        46 |       0.7089 |             0.7639 |       0.2278 |         -2 |   102.715  |
| S        | Y        |  23 |        18 |       0.2174 |             0.4322 |       0.2174 |         -2 |   143.107  |
| R        | L        | 158 |        69 |       0.5316 |             0.8099 |       0.2152 |         -2 |   101.88   |
| V        | F        |  56 |        36 |       0.2321 |             0.4791 |       0.2143 |         -1 |    49.9352 |
| L        | F        |  82 |        51 |       0.3659 |             0.4041 |       0.2073 |          0 |    21.8239 |

## Case-study genes (Test, >= 30 variants, both classes)

| SYMBOL   |   n |   n_positive |   n_negative |   errors |   error_rate |    MCC |
|:---------|----:|-------------:|-------------:|---------:|-------------:|-------:|
| KCNQ2    | 212 |          205 |            7 |        5 |       0.0236 | 0.7544 |
| KCNB1    | 144 |           39 |          105 |        9 |       0.0625 | 0.8619 |
| RET      |  80 |           45 |           35 |       15 |       0.1875 | 0.6205 |
| JAG1     |  66 |           17 |           49 |        9 |       0.1364 | 0.7306 |
| CHD2     |  51 |           16 |           35 |        5 |       0.098  | 0.7692 |
| OCA2     |  49 |           38 |           11 |        7 |       0.1429 | 0.7061 |
| ERCC6    |  45 |            6 |           39 |        3 |       0.0667 | 0.7845 |
| ZMIZ1    |  44 |            5 |           39 |        5 |       0.1136 | 0.6602 |
| FGFR2    |  43 |           35 |            8 |        2 |       0.0465 | 0.8464 |
| EEF1A2   |  35 |           29 |            6 |        2 |       0.0571 | 0.7897 |

## Ten worst genes by MCC (any cohort, >= 30 variants, both classes)

| dataset    | SYMBOL   |   n |   n_positive |   n_negative |   error_rate |    MCC |
|:-----------|:---------|----:|-------------:|-------------:|-------------:|-------:|
| UniProt    | RET      |  62 |           51 |           11 |       0.3548 | 0.0576 |
| ProteinGym | JAG1     |  33 |            5 |           28 |       0.3636 | 0.41   |
| ProteinGym | KCNB1    |  86 |           20 |           66 |       0.2326 | 0.5903 |
| Test       | RET      |  80 |           45 |           35 |       0.1875 | 0.6205 |
| Test       | ZMIZ1    |  44 |            5 |           39 |       0.1136 | 0.6602 |
| Test       | OCA2     |  49 |           38 |           11 |       0.1429 | 0.7061 |
| Test       | SMC3     |  33 |           27 |            6 |       0.1212 | 0.7149 |
| Test       | JAG1     |  66 |           17 |           49 |       0.1364 | 0.7306 |
| Test       | KCNQ2    | 212 |          205 |            7 |       0.0236 | 0.7544 |
| Test       | CYP17A1  |  34 |           29 |            5 |       0.0588 | 0.7655 |
