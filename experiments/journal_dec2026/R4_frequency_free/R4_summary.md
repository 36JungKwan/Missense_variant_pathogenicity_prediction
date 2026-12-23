# R4 - comparison without allele frequency on either side

TriMVPP Drop_AF uses the mean of the five stored validation thresholds (0.6260); the full model uses the validation ensemble threshold (0.687626). Holm correction covers all 48 tests in this table.

## Metrics

|                                                         |   AUPRC |   AUROC |    MCC |    n |
|:--------------------------------------------------------|--------:|--------:|-------:|-----:|
| ('ClinVarHQ', 'all', 'AlphaMissense')                   |  0.9545 |  0.9621 | 0.8032 |  703 |
| ('ClinVarHQ', 'all', 'REVEL')                           |  0.9738 |  0.977  | 0.8275 |  703 |
| ('ClinVarHQ', 'all', 'TriMVPP (full)')                  |  0.9905 |  0.9905 | 0.8946 |  703 |
| ('ClinVarHQ', 'all', 'TriMVPP Drop_AF')                 |  0.9375 |  0.9481 | 0.7387 |  703 |
| ('ProteinGym', 'all', 'AlphaMissense')                  |  0.9285 |  0.9395 | 0.7358 | 1472 |
| ('ProteinGym', 'all', 'REVEL')                          |  0.9393 |  0.9459 | 0.7471 | 1472 |
| ('ProteinGym', 'all', 'TriMVPP (full)')                 |  0.9164 |  0.9253 | 0.6652 | 1472 |
| ('ProteinGym', 'all', 'TriMVPP Drop_AF')                |  0.916  |  0.9318 | 0.7039 | 1472 |
| ('ProteinGym', 'disjoint_from_test', 'AlphaMissense')   |  0.913  |  0.9341 | 0.7454 |  783 |
| ('ProteinGym', 'disjoint_from_test', 'REVEL')           |  0.9274 |  0.9385 | 0.7153 |  783 |
| ('ProteinGym', 'disjoint_from_test', 'TriMVPP (full)')  |  0.9347 |  0.9473 | 0.6287 |  783 |
| ('ProteinGym', 'disjoint_from_test', 'TriMVPP Drop_AF') |  0.9329 |  0.9465 | 0.7521 |  783 |
| ('Test', 'all', 'AlphaMissense')                        |  0.9233 |  0.9686 | 0.7904 | 6095 |
| ('Test', 'all', 'REVEL')                                |  0.9305 |  0.9691 | 0.8148 | 6095 |
| ('Test', 'all', 'TriMVPP (full)')                       |  0.948  |  0.9746 | 0.8402 | 6095 |
| ('Test', 'all', 'TriMVPP Drop_AF')                      |  0.8987 |  0.956  | 0.7541 | 6095 |
| ('UniProt', 'all', 'AlphaMissense')                     |  0.8475 |  0.8573 | 0.56   | 1333 |
| ('UniProt', 'all', 'REVEL')                             |  0.9199 |  0.9316 | 0.7154 | 1333 |
| ('UniProt', 'all', 'TriMVPP (full)')                    |  0.8016 |  0.8162 | 0.5458 | 1333 |
| ('UniProt', 'all', 'TriMVPP Drop_AF')                   |  0.8308 |  0.8465 | 0.544  | 1333 |
| ('UniProt', 'disjoint_from_test', 'AlphaMissense')      |  0.636  |  0.7787 | 0.4189 |  883 |
| ('UniProt', 'disjoint_from_test', 'REVEL')              |  0.784  |  0.9078 | 0.6276 |  883 |
| ('UniProt', 'disjoint_from_test', 'TriMVPP (full)')     |  0.5638 |  0.7319 | 0.3965 |  883 |
| ('UniProt', 'disjoint_from_test', 'TriMVPP Drop_AF')    |  0.6204 |  0.7815 | 0.4224 |  883 |

## Paired tests against the published tools

| dataset    | subset             | model_a         | model_b       | metric   |    n |   estimate_a |   estimate_b |   delta |   ci_low |   ci_high |   p_value |   p_holm |
|:-----------|:-------------------|:----------------|:--------------|:---------|-----:|-------------:|-------------:|--------:|---------:|----------:|----------:|---------:|
| Test       | all                | TriMVPP Drop_AF | REVEL         | AUROC    | 6095 |       0.956  |       0.9691 | -0.0131 |  -0.0176 |   -0.0086 |    0      |   0      |
| Test       | all                | TriMVPP Drop_AF | REVEL         | MCC      | 6095 |       0.7541 |       0.8148 | -0.0607 |  -0.0796 |   -0.0417 |    0.0001 |   0.0039 |
| Test       | all                | TriMVPP (full)  | REVEL         | AUROC    | 6095 |       0.9746 |       0.9691 |  0.0055 |   0.0009 |    0.0101 |    0.02   |   0.3393 |
| Test       | all                | TriMVPP (full)  | REVEL         | MCC      | 6095 |       0.8402 |       0.8148 |  0.0254 |   0.0073 |    0.044  |    0.0074 |   0.1628 |
| Test       | all                | TriMVPP Drop_AF | AlphaMissense | AUROC    | 6095 |       0.956  |       0.9686 | -0.0126 |  -0.0167 |   -0.0086 |    0      |   0      |
| Test       | all                | TriMVPP Drop_AF | AlphaMissense | MCC      | 6095 |       0.7541 |       0.7904 | -0.0363 |  -0.0549 |   -0.0179 |    0.0002 |   0.0064 |
| Test       | all                | TriMVPP (full)  | AlphaMissense | AUROC    | 6095 |       0.9746 |       0.9686 |  0.006  |   0.0015 |    0.0105 |    0.0093 |   0.1959 |
| Test       | all                | TriMVPP (full)  | AlphaMissense | MCC      | 6095 |       0.8402 |       0.7904 |  0.0498 |   0.0307 |    0.0686 |    0.0001 |   0.0039 |
| ClinVarHQ  | all                | TriMVPP Drop_AF | REVEL         | AUROC    |  703 |       0.9481 |       0.977  | -0.0289 |  -0.0412 |   -0.0166 |    0      |   0.0002 |
| ClinVarHQ  | all                | TriMVPP Drop_AF | REVEL         | MCC      |  703 |       0.7387 |       0.8275 | -0.0888 |  -0.1417 |   -0.0347 |    0.0015 |   0.042  |
| ClinVarHQ  | all                | TriMVPP (full)  | REVEL         | AUROC    |  703 |       0.9905 |       0.977  |  0.0134 |   0.0051 |    0.0218 |    0.0016 |   0.0445 |
| ClinVarHQ  | all                | TriMVPP (full)  | REVEL         | MCC      |  703 |       0.8946 |       0.8275 |  0.0672 |   0.0203 |    0.1145 |    0.0048 |   0.1104 |
| ClinVarHQ  | all                | TriMVPP Drop_AF | AlphaMissense | AUROC    |  703 |       0.9481 |       0.9621 | -0.014  |  -0.0272 |   -0.0007 |    0.0388 |   0.5817 |
| ClinVarHQ  | all                | TriMVPP Drop_AF | AlphaMissense | MCC      |  703 |       0.7387 |       0.8032 | -0.0645 |  -0.1183 |   -0.0113 |    0.0177 |   0.3363 |
| ClinVarHQ  | all                | TriMVPP (full)  | AlphaMissense | AUROC    |  703 |       0.9905 |       0.9621 |  0.0284 |   0.0156 |    0.0412 |    0      |   0.0006 |
| ClinVarHQ  | all                | TriMVPP (full)  | AlphaMissense | MCC      |  703 |       0.8946 |       0.8032 |  0.0914 |   0.0426 |    0.1426 |    0.0002 |   0.0064 |
| ProteinGym | all                | TriMVPP Drop_AF | REVEL         | AUROC    | 1472 |       0.9318 |       0.9459 | -0.0141 |  -0.0249 |   -0.0032 |    0.0109 |   0.2178 |
| ProteinGym | all                | TriMVPP Drop_AF | REVEL         | MCC      | 1472 |       0.7039 |       0.7471 | -0.0432 |  -0.0814 |   -0.0049 |    0.0281 |   0.4496 |
| ProteinGym | all                | TriMVPP (full)  | REVEL         | AUROC    | 1472 |       0.9253 |       0.9459 | -0.0206 |  -0.0339 |   -0.0074 |    0.0023 |   0.0576 |
| ProteinGym | all                | TriMVPP (full)  | REVEL         | MCC      | 1472 |       0.6652 |       0.7471 | -0.082  |  -0.1238 |   -0.0401 |    0.0002 |   0.0064 |
| ProteinGym | all                | TriMVPP Drop_AF | AlphaMissense | AUROC    | 1472 |       0.9318 |       0.9395 | -0.0077 |  -0.0177 |    0.0023 |    0.1326 |   1      |
| ProteinGym | all                | TriMVPP Drop_AF | AlphaMissense | MCC      | 1472 |       0.7039 |       0.7358 | -0.0319 |  -0.0678 |    0.0032 |    0.0774 |   0.9716 |
| ProteinGym | all                | TriMVPP (full)  | AlphaMissense | AUROC    | 1472 |       0.9253 |       0.9395 | -0.0142 |  -0.0259 |   -0.0025 |    0.0178 |   0.3363 |
| ProteinGym | all                | TriMVPP (full)  | AlphaMissense | MCC      | 1472 |       0.6652 |       0.7358 | -0.0706 |  -0.1117 |   -0.0295 |    0.0005 |   0.0145 |
| ProteinGym | disjoint_from_test | TriMVPP Drop_AF | REVEL         | AUROC    |  783 |       0.9465 |       0.9385 |  0.008  |  -0.0079 |    0.024  |    0.3223 |   1      |
| ProteinGym | disjoint_from_test | TriMVPP Drop_AF | REVEL         | MCC      |  783 |       0.7521 |       0.7153 |  0.0368 |  -0.0132 |    0.0876 |    0.1555 |   1      |
| ProteinGym | disjoint_from_test | TriMVPP (full)  | REVEL         | AUROC    |  783 |       0.9473 |       0.9385 |  0.0088 |  -0.008  |    0.0256 |    0.3057 |   1      |
| ProteinGym | disjoint_from_test | TriMVPP (full)  | REVEL         | MCC      |  783 |       0.6287 |       0.7153 | -0.0865 |  -0.1406 |   -0.0326 |    0.0025 |   0.06   |
| ProteinGym | disjoint_from_test | TriMVPP Drop_AF | AlphaMissense | AUROC    |  783 |       0.9465 |       0.9341 |  0.0124 |  -0.0006 |    0.0254 |    0.0613 |   0.858  |
| ProteinGym | disjoint_from_test | TriMVPP Drop_AF | AlphaMissense | MCC      |  783 |       0.7521 |       0.7454 |  0.0067 |  -0.0359 |    0.0499 |    0.7574 |   1      |
| ProteinGym | disjoint_from_test | TriMVPP (full)  | AlphaMissense | AUROC    |  783 |       0.9473 |       0.9341 |  0.0132 |  -0.0013 |    0.0277 |    0.0747 |   0.9716 |
| ProteinGym | disjoint_from_test | TriMVPP (full)  | AlphaMissense | MCC      |  783 |       0.6287 |       0.7454 | -0.1166 |  -0.1671 |   -0.0635 |    0.0001 |   0.0039 |
| UniProt    | all                | TriMVPP Drop_AF | REVEL         | AUROC    | 1333 |       0.8465 |       0.9316 | -0.0851 |  -0.1015 |   -0.0687 |    0      |   0      |
| UniProt    | all                | TriMVPP Drop_AF | REVEL         | MCC      | 1333 |       0.544  |       0.7154 | -0.1714 |  -0.2138 |   -0.1283 |    0.0001 |   0.0039 |
| UniProt    | all                | TriMVPP (full)  | REVEL         | AUROC    | 1333 |       0.8162 |       0.9316 | -0.1154 |  -0.136  |   -0.0949 |    0      |   0      |
| UniProt    | all                | TriMVPP (full)  | REVEL         | MCC      | 1333 |       0.5458 |       0.7154 | -0.1695 |  -0.2157 |   -0.1224 |    0.0001 |   0.0039 |
| UniProt    | all                | TriMVPP Drop_AF | AlphaMissense | AUROC    | 1333 |       0.8465 |       0.8573 | -0.0109 |  -0.0257 |    0.0039 |    0.1498 |   1      |
| UniProt    | all                | TriMVPP Drop_AF | AlphaMissense | MCC      | 1333 |       0.544  |       0.56   | -0.0161 |  -0.0585 |    0.0254 |    0.4452 |   1      |
| UniProt    | all                | TriMVPP (full)  | AlphaMissense | AUROC    | 1333 |       0.8162 |       0.8573 | -0.0412 |  -0.0595 |   -0.0229 |    0      |   0.0004 |
| UniProt    | all                | TriMVPP (full)  | AlphaMissense | MCC      | 1333 |       0.5458 |       0.56   | -0.0142 |  -0.0606 |    0.0312 |    0.554  |   1      |
| UniProt    | disjoint_from_test | TriMVPP Drop_AF | REVEL         | AUROC    |  883 |       0.7815 |       0.9078 | -0.1263 |  -0.1546 |   -0.098  |    0      |   0      |
| UniProt    | disjoint_from_test | TriMVPP Drop_AF | REVEL         | MCC      |  883 |       0.4224 |       0.6276 | -0.2052 |  -0.2668 |   -0.1437 |    0.0001 |   0.0039 |
| UniProt    | disjoint_from_test | TriMVPP (full)  | REVEL         | AUROC    |  883 |       0.7319 |       0.9078 | -0.1759 |  -0.2117 |   -0.1401 |    0      |   0      |
| UniProt    | disjoint_from_test | TriMVPP (full)  | REVEL         | MCC      |  883 |       0.3965 |       0.6276 | -0.2311 |  -0.2977 |   -0.1666 |    0.0001 |   0.0039 |
| UniProt    | disjoint_from_test | TriMVPP Drop_AF | AlphaMissense | AUROC    |  883 |       0.7815 |       0.7787 |  0.0029 |  -0.0213 |    0.0271 |    0.817  |   1      |
| UniProt    | disjoint_from_test | TriMVPP Drop_AF | AlphaMissense | MCC      |  883 |       0.4224 |       0.4189 |  0.0035 |  -0.0543 |    0.0621 |    0.9105 |   1      |
| UniProt    | disjoint_from_test | TriMVPP (full)  | AlphaMissense | AUROC    |  883 |       0.7319 |       0.7787 | -0.0468 |  -0.0767 |   -0.0168 |    0.0022 |   0.0576 |
| UniProt    | disjoint_from_test | TriMVPP (full)  | AlphaMissense | MCC      |  883 |       0.3965 |       0.4189 | -0.0224 |  -0.0862 |    0.0408 |    0.4822 |   1      |
