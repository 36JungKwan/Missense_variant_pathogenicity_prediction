# D2 - primary statistical comparison on the five-seed ensemble

TriMVPP = mean probability over seeds 5, 6, 7, 37, 42, threshold 0.687626 (validation only). Holm is applied within each family: 16 primary hypotheses (REVEL, AlphaMissense x AUROC, MCC x 4 cohorts), the other 18 tools separately, McNemar separately.

## Pre-registered tools

| dataset    | model_b       | metric   |    n |   estimate_a |   estimate_b |   delta |   ci_low |   ci_high |   p_value |   p_holm |
|:-----------|:--------------|:---------|-----:|-------------:|-------------:|--------:|---------:|----------:|----------:|---------:|
| Test       | REVEL         | AUROC    | 6095 |       0.9746 |       0.9691 |  0.0055 |   0.0009 |    0.0101 |    0.02   |   0.0533 |
| Test       | REVEL         | MCC      | 6095 |       0.8402 |       0.8148 |  0.0254 |   0.0073 |    0.044  |    0.0074 |   0.037  |
| Test       | AlphaMissense | AUROC    | 6095 |       0.9746 |       0.9686 |  0.006  |   0.0015 |    0.0105 |    0.0093 |   0.0373 |
| Test       | AlphaMissense | MCC      | 6095 |       0.8402 |       0.7904 |  0.0498 |   0.0307 |    0.0686 |    0.0001 |   0.0013 |
| ClinVarHQ  | REVEL         | AUROC    |  703 |       0.9905 |       0.977  |  0.0134 |   0.0051 |    0.0218 |    0.0016 |   0.0132 |
| ClinVarHQ  | REVEL         | MCC      |  703 |       0.8946 |       0.8275 |  0.0672 |   0.0203 |    0.1145 |    0.0048 |   0.0288 |
| ClinVarHQ  | AlphaMissense | AUROC    |  703 |       0.9905 |       0.9621 |  0.0284 |   0.0156 |    0.0412 |    0      |   0.0002 |
| ClinVarHQ  | AlphaMissense | MCC      |  703 |       0.8946 |       0.8032 |  0.0914 |   0.0426 |    0.1426 |    0.0002 |   0.0022 |
| ProteinGym | REVEL         | AUROC    | 1472 |       0.9253 |       0.9459 | -0.0206 |  -0.0339 |   -0.0074 |    0.0023 |   0.0159 |
| ProteinGym | REVEL         | MCC      | 1472 |       0.6652 |       0.7471 | -0.082  |  -0.1238 |   -0.0401 |    0.0002 |   0.0022 |
| ProteinGym | AlphaMissense | AUROC    | 1472 |       0.9253 |       0.9395 | -0.0142 |  -0.0259 |   -0.0025 |    0.0178 |   0.0533 |
| ProteinGym | AlphaMissense | MCC      | 1472 |       0.6652 |       0.7358 | -0.0706 |  -0.1117 |   -0.0295 |    0.0005 |   0.0045 |
| UniProt    | REVEL         | AUROC    | 1333 |       0.8162 |       0.9316 | -0.1154 |  -0.136  |   -0.0949 |    0      |   0      |
| UniProt    | REVEL         | MCC      | 1333 |       0.5458 |       0.7154 | -0.1695 |  -0.2157 |   -0.1224 |    0.0001 |   0.0013 |
| UniProt    | AlphaMissense | AUROC    | 1333 |       0.8162 |       0.8573 | -0.0412 |  -0.0595 |   -0.0229 |    0      |   0.0002 |
| UniProt    | AlphaMissense | MCC      | 1333 |       0.5458 |       0.56   | -0.0142 |  -0.0606 |    0.0312 |    0.554  |   0.554  |

## Exact McNemar

| dataset    | model_b       |    n |   estimate_a |   estimate_b |   delta |   p_value |   p_holm |
|:-----------|:--------------|-----:|-------------:|-------------:|--------:|----------:|---------:|
| Test       | REVEL         | 6095 |          nan |          nan |     nan |    0.0056 |   0.0168 |
| Test       | AlphaMissense | 6095 |          nan |          nan |     nan |    0      |   0      |
| ClinVarHQ  | REVEL         |  703 |          nan |          nan |     nan |    0.014  |   0.028  |
| ClinVarHQ  | AlphaMissense |  703 |          nan |          nan |     nan |    0.0006 |   0.0025 |
| ProteinGym | REVEL         | 1472 |          nan |          nan |     nan |    0      |   0.0001 |
| ProteinGym | AlphaMissense | 1472 |          nan |          nan |     nan |    0.0002 |   0.0008 |
| UniProt    | REVEL         | 1333 |          nan |          nan |     nan |    0      |   0      |
| UniProt    | AlphaMissense | 1333 |          nan |          nan |     nan |    0.806  |   0.806  |

## All other tools

| dataset    | model_b        | metric   |    n |   coverage |   delta |   ci_low |   ci_high |   p_holm |
|:-----------|:---------------|:---------|-----:|-----------:|--------:|---------:|----------:|---------:|
| Test       | MutPred2       | AUROC    | 5264 |     0.8637 |  0.0074 |   0.0029 |    0.0118 |   0.0378 |
| Test       | MutPred2       | MCC      | 5264 |     0.8637 |  0.0096 |  -0.008  |    0.0274 |   1      |
| Test       | MetaSVM        | AUROC    | 6095 |     1      |  0.0372 |   0.0294 |    0.0451 |   0      |
| Test       | MetaSVM        | MCC      | 6095 |     1      |  0.1001 |   0.079  |    0.1213 |   0.0092 |
| Test       | MVP            | AUROC    | 6095 |     1      |  0.0232 |   0.0171 |    0.0294 |   0      |
| Test       | MVP            | MCC      | 6095 |     1      |  0.1162 |   0.0952 |    0.1376 |   0.0092 |
| Test       | MetaLR         | AUROC    | 6095 |     1      |  0.0375 |   0.0309 |    0.0441 |   0      |
| Test       | MetaLR         | MCC      | 6095 |     1      |  0.1453 |   0.1226 |    0.1682 |   0.0092 |
| Test       | gMVP           | AUROC    | 6095 |     1      |  0.0083 |   0.0032 |    0.0135 |   0.0469 |
| Test       | gMVP           | MCC      | 6095 |     1      |  0.1464 |   0.1282 |    0.1641 |   0.0092 |
| Test       | MutFormer      | AUROC    | 6095 |     1      |  0.0451 |   0.0382 |    0.052  |   0      |
| Test       | MutFormer      | MCC      | 6095 |     1      |  0.1536 |   0.1297 |    0.1773 |   0.0092 |
| Test       | Polyphen2_HVAR | AUROC    | 6095 |     1      |  0.0376 |   0.0312 |    0.044  |   0      |
| Test       | Polyphen2_HVAR | MCC      | 6095 |     1      |  0.1549 |   0.1336 |    0.1757 |   0.0092 |
| Test       | MisFit_D       | AUROC    | 6095 |     1      |  0.0332 |   0.0269 |    0.0395 |   0      |
| Test       | MisFit_D       | MCC      | 6095 |     1      |  0.1558 |   0.1359 |    0.1756 |   0.0092 |
| Test       | SIFT4G         | AUROC    | 6095 |     1      |  0.0529 |   0.0457 |    0.0601 |   0      |
| Test       | SIFT4G         | MCC      | 6095 |     1      |  0.1856 |   0.1637 |    0.2071 |   0.0092 |
| Test       | Polyphen2_HDIV | AUROC    | 6095 |     1      |  0.0514 |   0.0443 |    0.0585 |   0      |
| Test       | Polyphen2_HDIV | MCC      | 6095 |     1      |  0.1975 |   0.1769 |    0.2179 |   0.0092 |
| Test       | SIFT           | AUROC    | 6095 |     1      |  0.0498 |   0.0428 |    0.0568 |   0      |
| Test       | SIFT           | MCC      | 6095 |     1      |  0.2009 |   0.1808 |    0.221  |   0.0092 |
| Test       | CADD           | AUROC    | 6095 |     1      |  0.0428 |   0.0363 |    0.0494 |   0      |
| Test       | CADD           | MCC      | 6095 |     1      |  0.2223 |   0.2035 |    0.2404 |   0.0092 |
| Test       | LIST-S2        | AUROC    | 6095 |     1      |  0.068  |   0.06   |    0.0759 |   0      |
| Test       | LIST-S2        | MCC      | 6095 |     1      |  0.2303 |   0.2088 |    0.2514 |   0.0092 |
| Test       | M-CAP          | AUROC    | 6095 |     1      |  0.0362 |   0.0296 |    0.0428 |   0      |
| Test       | M-CAP          | MCC      | 6095 |     1      |  0.2675 |   0.2477 |    0.2867 |   0.0092 |
| Test       | PrimateAI      | AUROC    | 6095 |     1      |  0.0782 |   0.07   |    0.0863 |   0      |
| Test       | PrimateAI      | MCC      | 6095 |     1      |  0.3294 |   0.3032 |    0.3564 |   0.0092 |
| Test       | DANN           | AUROC    | 6095 |     1      |  0.0864 |   0.078  |    0.0948 |   0      |
| Test       | DANN           | MCC      | 6095 |     1      |  0.3424 |   0.3243 |    0.3602 |   0.0092 |
| Test       | MPC            | AUROC    | 6095 |     1      |  0.0858 |   0.0771 |    0.0945 |   0      |
| Test       | MPC            | MCC      | 6095 |     1      |  0.3818 |   0.3566 |    0.4069 |   0.0092 |
| Test       | popEVE         | AUROC    | 6095 |     1      |  0.0532 |   0.0462 |    0.0602 |   0      |
| Test       | popEVE         | MCC      | 6095 |     1      |  0.4385 |   0.4146 |    0.4625 |   0.0092 |
| ClinVarHQ  | MutPred2       | AUROC    |  535 |     0.761  |  0.0286 |   0.0144 |    0.0428 |   0.0072 |
| ClinVarHQ  | MutPred2       | MCC      |  535 |     0.761  |  0.0763 |   0.027  |    0.129  |   0.1064 |
| ClinVarHQ  | MetaSVM        | AUROC    |  703 |     1      |  0.05   |   0.0317 |    0.0684 |   0      |
| ClinVarHQ  | MetaSVM        | MCC      |  703 |     1      |  0.15   |   0.0963 |    0.2049 |   0.0092 |
| ClinVarHQ  | MVP            | AUROC    |  703 |     1      |  0.0366 |   0.0219 |    0.0513 |   0.0001 |
| ClinVarHQ  | MVP            | MCC      |  703 |     1      |  0.1925 |   0.1364 |    0.2496 |   0.0092 |
| ClinVarHQ  | MetaLR         | AUROC    |  703 |     1      |  0.0537 |   0.0364 |    0.0711 |   0      |
| ClinVarHQ  | MetaLR         | MCC      |  703 |     1      |  0.1869 |   0.1291 |    0.2458 |   0.0092 |
| ClinVarHQ  | gMVP           | AUROC    |  703 |     1      |  0.0236 |   0.0125 |    0.0346 |   0.0029 |
| ClinVarHQ  | gMVP           | MCC      |  703 |     1      |  0.1783 |   0.1278 |    0.2285 |   0.0092 |
| ClinVarHQ  | MutFormer      | AUROC    |  703 |     1      |  0.0478 |   0.0317 |    0.0639 |   0      |
| ClinVarHQ  | MutFormer      | MCC      |  703 |     1      |  0.1637 |   0.1051 |    0.2223 |   0.0092 |
| ClinVarHQ  | Polyphen2_HVAR | AUROC    |  703 |     1      |  0.0836 |   0.0626 |    0.1046 |   0      |
| ClinVarHQ  | Polyphen2_HVAR | MCC      |  703 |     1      |  0.2625 |   0.2031 |    0.324  |   0.0092 |
| ClinVarHQ  | MisFit_D       | AUROC    |  703 |     1      |  0.0545 |   0.0375 |    0.0716 |   0      |
| ClinVarHQ  | MisFit_D       | MCC      |  703 |     1      |  0.2332 |   0.1773 |    0.2901 |   0.0092 |
| ClinVarHQ  | SIFT4G         | AUROC    |  703 |     1      |  0.0987 |   0.0761 |    0.1213 |   0      |
| ClinVarHQ  | SIFT4G         | MCC      |  703 |     1      |  0.3044 |   0.2428 |    0.3667 |   0.0092 |
| ClinVarHQ  | Polyphen2_HDIV | AUROC    |  703 |     1      |  0.1079 |   0.0838 |    0.132  |   0      |
| ClinVarHQ  | Polyphen2_HDIV | MCC      |  703 |     1      |  0.3113 |   0.2516 |    0.3719 |   0.0092 |
| ClinVarHQ  | SIFT           | AUROC    |  703 |     1      |  0.1024 |   0.0795 |    0.1253 |   0      |
| ClinVarHQ  | SIFT           | MCC      |  703 |     1      |  0.3162 |   0.2584 |    0.3763 |   0.0092 |
| ClinVarHQ  | CADD           | AUROC    |  703 |     1      |  0.0776 |   0.0575 |    0.0977 |   0      |
| ClinVarHQ  | CADD           | MCC      |  703 |     1      |  0.3343 |   0.2817 |    0.3876 |   0.0092 |
| ClinVarHQ  | LIST-S2        | AUROC    |  703 |     1      |  0.1166 |   0.0921 |    0.1412 |   0      |
| ClinVarHQ  | LIST-S2        | MCC      |  703 |     1      |  0.3317 |   0.2707 |    0.3951 |   0.0092 |
| ClinVarHQ  | M-CAP          | AUROC    |  703 |     1      |  0.0664 |   0.0471 |    0.0857 |   0      |
| ClinVarHQ  | M-CAP          | MCC      |  703 |     1      |  0.3462 |   0.2921 |    0.401  |   0.0092 |
| ClinVarHQ  | PrimateAI      | AUROC    |  703 |     1      |  0.1376 |   0.1102 |    0.1651 |   0      |
| ClinVarHQ  | PrimateAI      | MCC      |  703 |     1      |  0.4532 |   0.3919 |    0.5168 |   0.0092 |
| ClinVarHQ  | DANN           | AUROC    |  703 |     1      |  0.1619 |   0.1321 |    0.1917 |   0      |
| ClinVarHQ  | DANN           | MCC      |  703 |     1      |  0.4957 |   0.4441 |    0.5477 |   0.0092 |
| ClinVarHQ  | MPC            | AUROC    |  703 |     1      |  0.1482 |   0.1197 |    0.1766 |   0      |
| ClinVarHQ  | MPC            | MCC      |  703 |     1      |  0.5391 |   0.4867 |    0.5942 |   0.0092 |
| ClinVarHQ  | popEVE         | AUROC    |  703 |     1      |  0.1136 |   0.0901 |    0.1371 |   0      |
| ClinVarHQ  | popEVE         | MCC      |  703 |     1      |  0.5588 |   0.513  |    0.6052 |   0.0092 |
| ProteinGym | MutPred2       | AUROC    | 1143 |     0.7765 | -0.0019 |  -0.0142 |    0.0104 |   1      |
| ProteinGym | MutPred2       | MCC      | 1143 |     0.7765 | -0.0707 |  -0.1079 |   -0.0328 |   0.0092 |
| ProteinGym | MetaSVM        | AUROC    | 1472 |     1      |  0.0222 |   0.0047 |    0.0397 |   0.3016 |
| ProteinGym | MetaSVM        | MCC      | 1472 |     1      |  0.0286 |  -0.0172 |    0.0734 |   1      |
| ProteinGym | MVP            | AUROC    | 1472 |     1      |  0.0032 |  -0.0137 |    0.0201 |   1      |
| ProteinGym | MVP            | MCC      | 1472 |     1      |  0.025  |  -0.0214 |    0.0709 |   1      |
| ProteinGym | MetaLR         | AUROC    | 1472 |     1      |  0.0411 |   0.0224 |    0.0598 |   0.0016 |
| ProteinGym | MetaLR         | MCC      | 1472 |     1      |  0.0873 |   0.0382 |    0.1356 |   0.0222 |
| ProteinGym | gMVP           | AUROC    | 1472 |     1      | -0.022  |  -0.0349 |   -0.0091 |   0.0278 |
| ProteinGym | gMVP           | MCC      | 1472 |     1      |  0.0283 |  -0.011  |    0.0668 |   1      |
| ProteinGym | MutFormer      | AUROC    | 1472 |     1      |  0.0453 |   0.0251 |    0.0655 |   0.0011 |
| ProteinGym | MutFormer      | MCC      | 1472 |     1      |  0.071  |   0.0199 |    0.1222 |   0.1512 |
| ProteinGym | Polyphen2_HVAR | AUROC    | 1472 |     1      |  0.0279 |   0.0117 |    0.0441 |   0.0245 |
| ProteinGym | Polyphen2_HVAR | MCC      | 1472 |     1      |  0.0449 |   0.0006 |    0.0892 |   0.8513 |
| ProteinGym | MisFit_D       | AUROC    | 1472 |     1      |  0.0337 |   0.0184 |    0.049  |   0.0015 |
| ProteinGym | MisFit_D       | MCC      | 1472 |     1      |  0.1031 |   0.0598 |    0.1469 |   0.0092 |
| ProteinGym | SIFT4G         | AUROC    | 1472 |     1      |  0.0634 |   0.0453 |    0.0816 |   0      |
| ProteinGym | SIFT4G         | MCC      | 1472 |     1      |  0.1123 |   0.0664 |    0.158  |   0.0092 |
| ProteinGym | Polyphen2_HDIV | AUROC    | 1472 |     1      |  0.0527 |   0.0346 |    0.0708 |   0      |
| ProteinGym | Polyphen2_HDIV | MCC      | 1472 |     1      |  0.1188 |   0.0749 |    0.1639 |   0.0092 |
| ProteinGym | SIFT           | AUROC    | 1472 |     1      |  0.0592 |   0.0405 |    0.0778 |   0      |
| ProteinGym | SIFT           | MCC      | 1472 |     1      |  0.1343 |   0.0891 |    0.1795 |   0.0092 |
| ProteinGym | CADD           | AUROC    | 1472 |     1      |  0.0156 |  -0      |    0.0311 |   0.8522 |
| ProteinGym | CADD           | MCC      | 1472 |     1      |  0.1213 |   0.0838 |    0.1594 |   0.0092 |
| ProteinGym | LIST-S2        | AUROC    | 1472 |     1      |  0.0626 |   0.0429 |    0.0824 |   0      |
| ProteinGym | LIST-S2        | MCC      | 1472 |     1      |  0.1282 |   0.0809 |    0.1739 |   0.0092 |
| ProteinGym | M-CAP          | AUROC    | 1472 |     1      |  0.0485 |   0.0291 |    0.0678 |   0.0001 |
| ProteinGym | M-CAP          | MCC      | 1472 |     1      |  0.2406 |   0.1964 |    0.2861 |   0.0092 |
| ProteinGym | PrimateAI      | AUROC    | 1472 |     1      |  0.0825 |   0.0618 |    0.1032 |   0      |
| ProteinGym | PrimateAI      | MCC      | 1472 |     1      |  0.2036 |   0.152  |    0.2554 |   0.0092 |
| ProteinGym | DANN           | AUROC    | 1472 |     1      |  0.0985 |   0.0764 |    0.1206 |   0      |
| ProteinGym | DANN           | MCC      | 1472 |     1      |  0.2714 |   0.2301 |    0.3128 |   0.0092 |
| ProteinGym | MPC            | AUROC    | 1472 |     1      |  0.0774 |   0.0565 |    0.0983 |   0      |
| ProteinGym | MPC            | MCC      | 1472 |     1      |  0.2166 |   0.1689 |    0.2651 |   0.0092 |
| ProteinGym | popEVE         | AUROC    | 1472 |     1      |  0.0417 |   0.0251 |    0.0584 |   0.0001 |
| ProteinGym | popEVE         | MCC      | 1472 |     1      |  0.283  |   0.2371 |    0.3292 |   0.0092 |
| UniProt    | MutPred2       | AUROC    |  971 |     0.7284 | -0.0154 |  -0.0357 |    0.0049 |   1      |
| UniProt    | MutPred2       | MCC      |  971 |     0.7284 | -0.0286 |  -0.0716 |    0.0145 |   1      |
| UniProt    | MetaSVM        | AUROC    | 1333 |     1      | -0.0731 |  -0.0963 |   -0.0499 |   0      |
| UniProt    | MetaSVM        | MCC      | 1333 |     1      | -0.0939 |  -0.1453 |   -0.0448 |   0.019  |
| UniProt    | MVP            | AUROC    | 1333 |     1      | -0.073  |  -0.0978 |   -0.0482 |   0      |
| UniProt    | MVP            | MCC      | 1333 |     1      | -0.0946 |  -0.1488 |   -0.0398 |   0.0222 |
| UniProt    | MetaLR         | AUROC    | 1333 |     1      | -0.0749 |  -0.0983 |   -0.0515 |   0      |
| UniProt    | MetaLR         | MCC      | 1333 |     1      | -0.076  |  -0.1297 |   -0.0223 |   0.1378 |
| UniProt    | gMVP           | AUROC    | 1333 |     1      | -0.069  |  -0.0883 |   -0.0498 |   0      |
| UniProt    | gMVP           | MCC      | 1333 |     1      | -0.0264 |  -0.0722 |    0.0195 |   1      |
| UniProt    | MutFormer      | AUROC    | 1333 |     1      | -0.073  |  -0.0986 |   -0.0473 |   0      |
| UniProt    | MutFormer      | MCC      | 1333 |     1      | -0.0593 |  -0.1165 |   -0.0038 |   0.8119 |
| UniProt    | Polyphen2_HVAR | AUROC    | 1333 |     1      |  0.0022 |  -0.0199 |    0.0243 |   1      |
| UniProt    | Polyphen2_HVAR | MCC      | 1333 |     1      |  0.0509 |   0.0022 |    0.1012 |   0.8119 |
| UniProt    | MisFit_D       | AUROC    | 1333 |     1      |  0.0018 |  -0.0186 |    0.0221 |   1      |
| UniProt    | MisFit_D       | MCC      | 1333 |     1      |  0.0758 |   0.0295 |    0.1229 |   0.0434 |
| UniProt    | SIFT4G         | AUROC    | 1333 |     1      |  0.0291 |   0.0051 |    0.0532 |   0.3894 |
| UniProt    | SIFT4G         | MCC      | 1333 |     1      |  0.1037 |   0.053  |    0.1554 |   0.0092 |
| UniProt    | Polyphen2_HDIV | AUROC    | 1333 |     1      |  0.0223 |  -0.0015 |    0.0461 |   1      |
| UniProt    | Polyphen2_HDIV | MCC      | 1333 |     1      |  0.0985 |   0.0485 |    0.1488 |   0.0117 |
| UniProt    | SIFT           | AUROC    | 1333 |     1      |  0.0276 |   0.0032 |    0.052  |   0.5545 |
| UniProt    | SIFT           | MCC      | 1333 |     1      |  0.1288 |   0.0768 |    0.1825 |   0.0092 |
| UniProt    | CADD           | AUROC    | 1333 |     1      | -0.0184 |  -0.0401 |    0.0034 |   1      |
| UniProt    | CADD           | MCC      | 1333 |     1      |  0.0878 |   0.0412 |    0.136  |   0.0092 |
| UniProt    | LIST-S2        | AUROC    | 1333 |     1      |  0.0188 |  -0.0062 |    0.0437 |   1      |
| UniProt    | LIST-S2        | MCC      | 1333 |     1      |  0.0863 |   0.0363 |    0.1381 |   0.0222 |
| UniProt    | M-CAP          | AUROC    | 1333 |     1      | -0.0644 |  -0.0882 |   -0.0407 |   0      |
| UniProt    | M-CAP          | MCC      | 1333 |     1      | -0.0143 |  -0.064  |    0.0377 |   1      |
| UniProt    | PrimateAI      | AUROC    | 1333 |     1      |  0.0417 |   0.0153 |    0.0681 |   0.0577 |
| UniProt    | PrimateAI      | MCC      | 1333 |     1      |  0.2677 |   0.2102 |    0.3246 |   0.0092 |
| UniProt    | DANN           | AUROC    | 1333 |     1      |  0.0411 |   0.0131 |    0.0691 |   0.1074 |
| UniProt    | DANN           | MCC      | 1333 |     1      |  0.237  |   0.1856 |    0.289  |   0.0092 |
| UniProt    | MPC            | AUROC    | 1333 |     1      |  0.0387 |   0.0115 |    0.066  |   0.1378 |
| UniProt    | MPC            | MCC      | 1333 |     1      |  0.3376 |   0.2799 |    0.3985 |   0.0092 |
| UniProt    | popEVE         | AUROC    | 1333 |     1      |  0.0191 |  -0.0018 |    0.0401 |   1      |
| UniProt    | popEVE         | MCC      | 1333 |     1      |  0.3718 |   0.3181 |    0.4279 |   0.0092 |

## Ensemble versus the seed-37 tables of notebook 22

| dataset    | model_b       | metric   |   delta_seed37 |   delta_ens |   p_holm_seed37 |   p_holm_ens | sign_changed   | significance_changed   |
|:-----------|:--------------|:---------|---------------:|------------:|----------------:|-------------:|:---------------|:-----------------------|
| Test       | REVEL         | AUROC    |         0.0045 |      0.0055 |          0.1167 |       0.0533 | False          | False                  |
| Test       | REVEL         | MCC      |         0.0276 |      0.0254 |          0.0182 |       0.037  | False          | False                  |
| Test       | AlphaMissense | AUROC    |         0.0049 |      0.006  |          0.1024 |       0.0373 | False          | True                   |
| Test       | AlphaMissense | MCC      |         0.052  |      0.0498 |          0.0013 |       0.0013 | False          | False                  |
| ClinVarHQ  | REVEL         | AUROC    |         0.0123 |      0.0134 |          0.0176 |       0.0132 | False          | False                  |
| ClinVarHQ  | REVEL         | MCC      |         0.0668 |      0.0672 |          0.029  |       0.0288 | False          | False                  |
| ClinVarHQ  | AlphaMissense | AUROC    |         0.0273 |      0.0284 |          0.0004 |       0.0002 | False          | False                  |
| ClinVarHQ  | AlphaMissense | MCC      |         0.091  |      0.0914 |          0.0033 |       0.0022 | False          | False                  |
| ProteinGym | REVEL         | AUROC    |        -0.0223 |     -0.0206 |          0.0081 |       0.0159 | False          | False                  |
| ProteinGym | REVEL         | MCC      |        -0.0726 |     -0.082  |          0.004  |       0.0022 | False          | False                  |
| ProteinGym | AlphaMissense | AUROC    |        -0.0159 |     -0.0142 |          0.0335 |       0.0533 | False          | True                   |
| ProteinGym | AlphaMissense | MCC      |        -0.0612 |     -0.0706 |          0.0182 |       0.0045 | False          | False                  |
| UniProt    | REVEL         | AUROC    |        -0.1152 |     -0.1154 |          0      |       0      | False          | False                  |
| UniProt    | REVEL         | MCC      |        -0.1768 |     -0.1695 |          0.0013 |       0.0013 | False          | False                  |
| UniProt    | AlphaMissense | AUROC    |        -0.041  |     -0.0412 |          0.0002 |       0.0002 | False          | False                  |
| UniProt    | AlphaMissense | MCC      |        -0.0214 |     -0.0142 |          0.368  |       0.554  | False          | False                  |

Sign of the difference changed in 0 of 16 primary comparisons; whether the comparison passes Holm at 0.05 changed in 2.
