# T9 - inheritance mode and the frequency prior

## Cohort coverage by GenCC mode

| dataset    |    n |   not_in_gencc |   AD |   AR |   ambiguous |   n_genes |
|:-----------|-----:|---------------:|-----:|-----:|------------:|----------:|
| Test       | 6095 |           2221 | 2074 | 1521 |         279 |       934 |
| ClinVarHQ  |  703 |             73 |  327 |  210 |          93 |       238 |
| ProteinGym | 1472 |             26 |  847 |  482 |         117 |       174 |
| UniProt    | 1333 |            441 |  301 |  454 |         137 |       466 |

## MCC, sensitivity and specificity by mode

| dataset    | inheritance   |    n |   n_positive |   n_negative |   n_genes | model           |      MCC |   Sensitivity |   Specificity |    AUROC |
|:-----------|:--------------|-----:|-------------:|-------------:|----------:|:----------------|---------:|--------------:|--------------:|---------:|
| Test       | AD            | 2074 |          817 |         1257 |       107 | TriMVPP         |   0.8214 |        0.9217 |        0.9077 |   0.9709 |
| Test       | AD            | 2074 |          817 |         1257 |       107 | TriMVPP Drop_AF |   0.7363 |        0.8262 |        0.9061 |   0.9376 |
| Test       | AR            | 1521 |          594 |          927 |       193 | TriMVPP         |   0.8559 |        0.8805 |        0.9644 |   0.9785 |
| Test       | AR            | 1521 |          594 |          927 |       193 | TriMVPP Drop_AF |   0.7411 |        0.8064 |        0.9234 |   0.953  |
| Test       | not_in_gencc  | 2221 |           49 |         2172 |       609 | TriMVPP         |   0.4409 |        0.4898 |        0.9848 |   0.8977 |
| Test       | not_in_gencc  | 2221 |           49 |         2172 |       609 | TriMVPP Drop_AF |   0.2506 |        0.3469 |        0.971  |   0.8829 |
| ClinVarHQ  | AD            |  327 |          174 |          153 |        64 | TriMVPP         |   0.9144 |        0.9483 |        0.9673 |   0.9888 |
| ClinVarHQ  | AD            |  327 |          174 |          153 |        64 | TriMVPP Drop_AF |   0.7315 |        0.8506 |        0.8824 |   0.9442 |
| ClinVarHQ  | AR            |  210 |          102 |          108 |        97 | TriMVPP         |   0.9352 |        0.9314 |        1      |   0.9987 |
| ClinVarHQ  | AR            |  210 |          102 |          108 |        97 | TriMVPP Drop_AF |   0.7431 |        0.8431 |        0.8981 |   0.9571 |
| ClinVarHQ  | not_in_gencc  |   73 |            0 |           73 |        58 | TriMVPP         | nan      |      nan      |        1      | nan      |
| ClinVarHQ  | not_in_gencc  |   73 |            0 |           73 |        58 | TriMVPP Drop_AF | nan      |      nan      |        0.8767 | nan      |
| ProteinGym | AD            |  847 |          383 |          464 |        63 | TriMVPP         |   0.7366 |        0.9426 |        0.7953 |   0.9453 |
| ProteinGym | AD            |  847 |          383 |          464 |        63 | TriMVPP Drop_AF |   0.7042 |        0.8303 |        0.8728 |   0.9291 |
| ProteinGym | AR            |  482 |          200 |          282 |        88 | TriMVPP         |   0.5975 |        0.895  |        0.7092 |   0.9142 |
| ProteinGym | AR            |  482 |          200 |          282 |        88 | TriMVPP Drop_AF |   0.7139 |        0.835  |        0.8794 |   0.935  |
| ProteinGym | not_in_gencc  |   26 |            7 |           19 |         8 | TriMVPP         |   0.1052 |        0.4286 |        0.6842 |   0.609  |
| ProteinGym | not_in_gencc  |   26 |            7 |           19 |         8 | TriMVPP Drop_AF |   0.0792 |        0.2857 |        0.7895 |   0.7594 |
| UniProt    | AD            |  301 |          221 |           80 |        65 | TriMVPP         |   0.422  |        0.7783 |        0.675  |   0.7495 |
| UniProt    | AD            |  301 |          221 |           80 |        65 | TriMVPP Drop_AF |   0.3127 |        0.6742 |        0.675  |   0.7235 |
| UniProt    | AR            |  454 |          316 |          138 |       127 | TriMVPP         |   0.5354 |        0.8418 |        0.7029 |   0.8413 |
| UniProt    | AR            |  454 |          316 |          138 |       127 | TriMVPP Drop_AF |   0.55   |        0.7975 |        0.7826 |   0.8635 |
| UniProt    | not_in_gencc  |  441 |           18 |          423 |       250 | TriMVPP         |   0.1346 |        0.5    |        0.7849 |   0.5976 |
| UniProt    | not_in_gencc  |  441 |           18 |          423 |       250 | TriMVPP Drop_AF |   0.0967 |        0.3333 |        0.8463 |   0.6409 |

## Missed pathogenic variants, common (gnomADe_AF > 1e-4) vs rare

| dataset    | inheritance   | model           |   n_pathogenic_common |   miss_rate_common |   n_pathogenic_rare |   miss_rate_rare |
|:-----------|:--------------|:----------------|----------------------:|-------------------:|--------------------:|-----------------:|
| Test       | AD            | TriMVPP         |                     0 |           nan      |                 817 |           0.0783 |
| Test       | AD            | TriMVPP Drop_AF |                     0 |           nan      |                 817 |           0.1738 |
| Test       | AR            | TriMVPP         |                    17 |             0.8824 |                 577 |           0.0971 |
| Test       | AR            | TriMVPP Drop_AF |                    17 |             0.2941 |                 577 |           0.1906 |
| Test       | not_in_gencc  | TriMVPP         |                     2 |             1      |                  47 |           0.4894 |
| Test       | not_in_gencc  | TriMVPP Drop_AF |                     2 |             1      |                  47 |           0.6383 |
| ClinVarHQ  | AD            | TriMVPP         |                     1 |             1      |                 173 |           0.0462 |
| ClinVarHQ  | AD            | TriMVPP Drop_AF |                     1 |             0      |                 173 |           0.1503 |
| ClinVarHQ  | AR            | TriMVPP         |                     2 |             0.5    |                 100 |           0.06   |
| ClinVarHQ  | AR            | TriMVPP Drop_AF |                     2 |             0.5    |                 100 |           0.15   |
| ClinVarHQ  | not_in_gencc  | TriMVPP         |                     0 |           nan      |                   0 |         nan      |
| ClinVarHQ  | not_in_gencc  | TriMVPP Drop_AF |                     0 |           nan      |                   0 |         nan      |
| ProteinGym | AD            | TriMVPP         |                     0 |           nan      |                 383 |           0.0574 |
| ProteinGym | AD            | TriMVPP Drop_AF |                     0 |           nan      |                 383 |           0.1697 |
| ProteinGym | AR            | TriMVPP         |                     4 |             0.75   |                 196 |           0.0918 |
| ProteinGym | AR            | TriMVPP Drop_AF |                     4 |             0      |                 196 |           0.1684 |
| ProteinGym | not_in_gencc  | TriMVPP         |                     1 |             1      |                   6 |           0.5    |
| ProteinGym | not_in_gencc  | TriMVPP Drop_AF |                     1 |             1      |                   6 |           0.6667 |
| UniProt    | AD            | TriMVPP         |                     9 |             1      |                 212 |           0.1887 |
| UniProt    | AD            | TriMVPP Drop_AF |                     9 |             0.8889 |                 212 |           0.3019 |
| UniProt    | AR            | TriMVPP         |                    22 |             0.9091 |                 294 |           0.102  |
| UniProt    | AR            | TriMVPP Drop_AF |                    22 |             0.5455 |                 294 |           0.1769 |
| UniProt    | not_in_gencc  | TriMVPP         |                     4 |             1      |                  14 |           0.3571 |
| UniProt    | not_in_gencc  | TriMVPP Drop_AF |                     4 |             1      |                  14 |           0.5714 |

## Paired bootstrap, TriMVPP vs Drop_AF inside each mode

| dataset    | inheritance   |    n |   estimate_a |   estimate_b |   delta |   ci_low |   ci_high |   p_value |   p_holm |
|:-----------|:--------------|-----:|-------------:|-------------:|--------:|---------:|----------:|----------:|---------:|
| Test       | AD            | 2074 |       0.8214 |       0.7363 |  0.085  |   0.0582 |    0.1121 |    0.0001 |   0.0011 |
| Test       | AR            | 1521 |       0.8559 |       0.7411 |  0.1148 |   0.0823 |    0.1483 |    0.0001 |   0.0011 |
| Test       | not_in_gencc  | 2221 |       0.4409 |       0.2506 |  0.1902 |   0.1068 |    0.2787 |    0.0001 |   0.0011 |
| ClinVarHQ  | AD            |  327 |       0.9144 |       0.7315 |  0.1829 |   0.1148 |    0.2528 |    0.0001 |   0.0011 |
| ClinVarHQ  | AR            |  210 |       0.9352 |       0.7431 |  0.1921 |   0.1062 |    0.2843 |    0.0001 |   0.0011 |
| ProteinGym | AD            |  847 |       0.7366 |       0.7042 |  0.0324 |  -0.0132 |    0.0802 |    0.1758 |   0.7031 |
| ProteinGym | AR            |  482 |       0.5975 |       0.7139 | -0.1164 |  -0.1817 |   -0.051  |    0.0005 |   0.003  |
| ProteinGym | not_in_gencc  |   26 |       0.1052 |       0.0792 |  0.026  |  -0.28   |    0.3839 |    0.897  |   1      |
| UniProt    | AD            |  301 |       0.422  |       0.3127 |  0.1093 |   0.024  |    0.1958 |    0.0135 |   0.0675 |
| UniProt    | AR            |  454 |       0.5354 |       0.55   | -0.0146 |  -0.0907 |    0.0609 |    0.7092 |   1      |
| UniProt    | not_in_gencc  |  441 |       0.1346 |       0.0967 |  0.0379 |  -0.0429 |    0.1326 |    0.3964 |   1      |
