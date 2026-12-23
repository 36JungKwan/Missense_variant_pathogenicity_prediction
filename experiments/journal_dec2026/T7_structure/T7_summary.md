# T7 - structural context of correct and incorrect calls

## Annotation audit

| dataset    |    n |   ok |   reference_aa_mismatch |   HTTPError |   position_outside_model |   n_accessions |
|:-----------|-----:|-----:|------------------------:|------------:|-------------------------:|---------------:|
| Test       | 6095 | 5888 |                     165 |          38 |                        4 |            934 |
| ClinVarHQ  |  703 |  654 |                      48 |           1 |                        0 |            238 |
| ProteinGym | 1472 | 1421 |                      45 |           6 |                        0 |            174 |
| UniProt    | 1333 | 1296 |                      34 |           2 |                        1 |            466 |

## MCC by burial (RSA < 0.2 = buried)

|                           |   AlphaMissense |   Drop_AF |   REVEL |   TriMVPP |
|:--------------------------|----------------:|----------:|--------:|----------:|
| ('ClinVarHQ', 'buried')   |          0.5819 |    0.5068 |  0.7064 |    0.781  |
| ('ClinVarHQ', 'exposed')  |          0.8323 |    0.7494 |  0.789  |    0.9053 |
| ('ProteinGym', 'buried')  |          0.5477 |    0.4496 |  0.6036 |    0.4304 |
| ('ProteinGym', 'exposed') |          0.7482 |    0.726  |  0.7234 |    0.654  |
| ('Test', 'buried')        |          0.7102 |    0.6567 |  0.7923 |    0.8101 |
| ('Test', 'exposed')       |          0.7551 |    0.7127 |  0.7467 |    0.7915 |
| ('UniProt', 'buried')     |          0.406  |    0.373  |  0.6036 |    0.3638 |
| ('UniProt', 'exposed')    |          0.5295 |    0.5082 |  0.7008 |    0.5301 |

## MCC by pLDDT bin

|                         |   AlphaMissense |   Drop_AF |   REVEL |   TriMVPP |
|:------------------------|----------------:|----------:|--------:|----------:|
| ('ClinVarHQ', '50-70')  |          0.8245 |    0.8199 |  0.9113 |    0.9113 |
| ('ClinVarHQ', '70-90')  |          0.824  |    0.7187 |  0.7669 |    0.8361 |
| ('ClinVarHQ', '<50')    |          0.6826 |    0.4225 |  0.6403 |    0.7255 |
| ('ClinVarHQ', '>90')    |          0.7023 |    0.6321 |  0.7635 |    0.8796 |
| ('ProteinGym', '50-70') |          0.7617 |    0.8041 |  0.8874 |    0.5087 |
| ('ProteinGym', '70-90') |          0.7245 |    0.6989 |  0.6864 |    0.519  |
| ('ProteinGym', '<50')   |          0.4472 |    0.3867 |  0.4426 |    0.2789 |
| ('ProteinGym', '>90')   |          0.6523 |    0.5625 |  0.6645 |    0.6242 |
| ('Test', '50-70')       |          0.7266 |    0.7214 |  0.7378 |    0.7319 |
| ('Test', '70-90')       |          0.7764 |    0.6998 |  0.7424 |    0.7914 |
| ('Test', '<50')         |          0.3607 |    0.4105 |  0.4321 |    0.5139 |
| ('Test', '>90')         |          0.7621 |    0.7063 |  0.8123 |    0.8329 |
| ('UniProt', '50-70')    |          0.5338 |    0.6213 |  0.8152 |    0.4352 |
| ('UniProt', '70-90')    |          0.5406 |    0.4496 |  0.6765 |    0.4274 |
| ('UniProt', '<50')      |          0.2695 |    0.3399 |  0.5429 |    0.3861 |
| ('UniProt', '>90')      |          0.4913 |    0.4681 |  0.6633 |    0.4985 |

## MCC inside and outside Pfam domains

|                                  |   AlphaMissense |   Drop_AF |   REVEL |   TriMVPP |
|:---------------------------------|----------------:|----------:|--------:|----------:|
| ('ClinVarHQ', 'in domain')       |          0.7531 |    0.7028 |  0.7856 |    0.8893 |
| ('ClinVarHQ', 'outside domain')  |          0.816  |    0.7066 |  0.8112 |    0.8473 |
| ('ProteinGym', 'in domain')      |          0.7115 |    0.654  |  0.7093 |    0.6359 |
| ('ProteinGym', 'outside domain') |          0.6604 |    0.6615 |  0.675  |    0.5757 |
| ('Test', 'in domain')            |          0.7819 |    0.7328 |  0.8114 |    0.8389 |
| ('Test', 'outside domain')       |          0.7043 |    0.6796 |  0.7167 |    0.7574 |
| ('UniProt', 'in domain')         |          0.5066 |    0.4655 |  0.6615 |    0.4829 |
| ('UniProt', 'outside domain')    |          0.556  |    0.5888 |  0.7389 |    0.5661 |

## MCC by secondary structure

|                     |   AlphaMissense |   Drop_AF |   REVEL |   TriMVPP |
|:--------------------|----------------:|----------:|--------:|----------:|
| ('ClinVarHQ', 'C')  |          0.8863 |    0.7802 |  0.8282 |    0.9076 |
| ('ClinVarHQ', 'E')  |          0.6743 |    0.6444 |  0.821  |    0.8055 |
| ('ClinVarHQ', 'H')  |          0.7316 |    0.6633 |  0.7391 |    0.897  |
| ('ClinVarHQ', 'T')  |          0.8792 |    0.843  |  1      |    0.8517 |
| ('ProteinGym', 'C') |          0.769  |    0.7506 |  0.7825 |    0.7345 |
| ('ProteinGym', 'E') |          0.6454 |    0.5662 |  0.7152 |    0.5517 |
| ('ProteinGym', 'H') |          0.7143 |    0.6825 |  0.7042 |    0.6358 |
| ('ProteinGym', 'T') |          0.7784 |    0.6944 |  0.7015 |    0.4747 |
| ('Test', 'C')       |          0.7723 |    0.747  |  0.8109 |    0.8267 |
| ('Test', 'E')       |          0.7262 |    0.7196 |  0.7688 |    0.8102 |
| ('Test', 'H')       |          0.7954 |    0.7411 |  0.8115 |    0.8389 |
| ('Test', 'T')       |          0.7844 |    0.707  |  0.7618 |    0.8058 |
| ('UniProt', 'C')    |          0.591  |    0.5917 |  0.7418 |    0.5872 |
| ('UniProt', 'E')    |          0.4776 |    0.4798 |  0.5741 |    0.5492 |
| ('UniProt', 'H')    |          0.5144 |    0.494  |  0.71   |    0.4961 |
| ('UniProt', 'T')    |          0.5726 |    0.492  |  0.7469 |    0.4425 |

## Paired bootstrap, TriMVPP vs published tools inside each stratum

| dataset    | stratum_type        | stratum        | model_b       |   n_paired |   estimate_a |   estimate_b |   delta |   ci_low |   ci_high |   p_value |   p_holm |
|:-----------|:--------------------|:---------------|:--------------|-----------:|-------------:|-------------:|--------:|---------:|----------:|----------:|---------:|
| Test       | plddt_bin           | 50-70          | REVEL         |        464 |       0.7319 |       0.7378 | -0.0059 |  -0.1103 |    0.0996 |    0.9127 |   1      |
| Test       | plddt_bin           | 50-70          | AlphaMissense |        464 |       0.7319 |       0.7266 |  0.0053 |  -0.1055 |    0.1173 |    0.9291 |   1      |
| Test       | plddt_bin           | 70-90          | REVEL         |       1217 |       0.7914 |       0.7424 |  0.049  |   0.0044 |    0.0941 |    0.0324 |   1      |
| Test       | plddt_bin           | 70-90          | AlphaMissense |       1217 |       0.7914 |       0.7764 |  0.0151 |  -0.0279 |    0.059  |    0.4937 |   1      |
| Test       | plddt_bin           | <50            | REVEL         |       2004 |       0.5139 |       0.4321 |  0.0818 |  -0.065  |    0.2269 |    0.2752 |   1      |
| Test       | plddt_bin           | <50            | AlphaMissense |       2004 |       0.5139 |       0.3607 |  0.1532 |   0.0267 |    0.2823 |    0.0177 |   1      |
| Test       | plddt_bin           | >90            | REVEL         |       2203 |       0.8329 |       0.8123 |  0.0206 |  -0.0074 |    0.0491 |    0.1479 |   1      |
| Test       | plddt_bin           | >90            | AlphaMissense |       2203 |       0.8329 |       0.7621 |  0.0708 |   0.0412 |    0.1008 |    0.0001 |   0.0096 |
| Test       | burial              | buried         | REVEL         |       1432 |       0.8101 |       0.7923 |  0.0178 |  -0.0204 |    0.0553 |    0.3587 |   1      |
| Test       | burial              | buried         | AlphaMissense |       1432 |       0.8101 |       0.7102 |  0.0999 |   0.0587 |    0.1415 |    0.0001 |   0.0096 |
| Test       | burial              | exposed        | REVEL         |       4456 |       0.7915 |       0.7467 |  0.0448 |   0.0148 |    0.0751 |    0.0056 |   0.3864 |
| Test       | burial              | exposed        | AlphaMissense |       4456 |       0.7915 |       0.7551 |  0.0364 |   0.0064 |    0.0656 |    0.0152 |   0.9119 |
| Test       | domain              | in domain      | REVEL         |       2893 |       0.8389 |       0.8114 |  0.0275 |   0.0033 |    0.0519 |    0.0266 |   1      |
| Test       | domain              | in domain      | AlphaMissense |       2893 |       0.8389 |       0.7819 |  0.057  |   0.0306 |    0.0829 |    0.0002 |   0.017  |
| Test       | domain              | outside domain | REVEL         |       2995 |       0.7574 |       0.7167 |  0.0407 |  -0.004  |    0.0861 |    0.0775 |   1      |
| Test       | domain              | outside domain | AlphaMissense |       2995 |       0.7574 |       0.7043 |  0.0531 |   0.0075 |    0.0988 |    0.0217 |   1      |
| Test       | secondary_structure | C              | REVEL         |       2760 |       0.8267 |       0.8109 |  0.0158 |  -0.0202 |    0.0511 |    0.3856 |   1      |
| Test       | secondary_structure | C              | AlphaMissense |       2760 |       0.8267 |       0.7723 |  0.0544 |   0.0183 |    0.0909 |    0.0034 |   0.2448 |
| Test       | secondary_structure | E              | REVEL         |        670 |       0.8102 |       0.7688 |  0.0414 |  -0.0109 |    0.0932 |    0.1236 |   1      |
| Test       | secondary_structure | E              | AlphaMissense |        670 |       0.8102 |       0.7262 |  0.084  |   0.0251 |    0.1442 |    0.0063 |   0.4221 |
| Test       | secondary_structure | H              | REVEL         |       2026 |       0.8389 |       0.8115 |  0.0275 |  -0.0016 |    0.0569 |    0.0664 |   1      |
| Test       | secondary_structure | H              | AlphaMissense |       2026 |       0.8389 |       0.7954 |  0.0435 |   0.0139 |    0.0744 |    0.0042 |   0.294  |
| Test       | secondary_structure | T              | REVEL         |        432 |       0.8058 |       0.7618 |  0.0439 |  -0.0311 |    0.1201 |    0.2512 |   1      |
| Test       | secondary_structure | T              | AlphaMissense |        432 |       0.8058 |       0.7844 |  0.0213 |  -0.0511 |    0.0937 |    0.5464 |   1      |
| ClinVarHQ  | plddt_bin           | 50-70          | REVEL         |         49 |       0.9113 |       0.9113 |  0      |  -0.174  |    0.1755 |    1      |   1      |
| ClinVarHQ  | plddt_bin           | 50-70          | AlphaMissense |         49 |       0.9113 |       0.8245 |  0.0868 |  -0.0864 |    0.2606 |    0.3914 |   1      |
| ClinVarHQ  | plddt_bin           | 70-90          | REVEL         |        146 |       0.8361 |       0.7669 |  0.0692 |  -0.0498 |    0.1929 |    0.2649 |   1      |
| ClinVarHQ  | plddt_bin           | 70-90          | AlphaMissense |        146 |       0.8361 |       0.824  |  0.0121 |  -0.0945 |    0.1249 |    0.8271 |   1      |
| ClinVarHQ  | plddt_bin           | <50            | REVEL         |        149 |       0.7255 |       0.6403 |  0.0852 |  -0.2556 |    0.3982 |    0.6209 |   1      |
| ClinVarHQ  | plddt_bin           | <50            | AlphaMissense |        149 |       0.7255 |       0.6826 |  0.0429 |  -0.3167 |    0.3982 |    0.8326 |   1      |
| ClinVarHQ  | plddt_bin           | >90            | REVEL         |        310 |       0.8796 |       0.7635 |  0.1161 |   0.0326 |    0.2038 |    0.0095 |   0.6269 |
| ClinVarHQ  | plddt_bin           | >90            | AlphaMissense |        310 |       0.8796 |       0.7023 |  0.1773 |   0.0889 |    0.2667 |    0.0001 |   0.0096 |
| ClinVarHQ  | burial              | buried         | REVEL         |        244 |       0.781  |       0.7064 |  0.0746 |  -0.0444 |    0.2019 |    0.2386 |   1      |
| ClinVarHQ  | burial              | buried         | AlphaMissense |        244 |       0.781  |       0.5819 |  0.1991 |   0.0782 |    0.3268 |    0.0025 |   0.1825 |
| ClinVarHQ  | burial              | exposed        | REVEL         |        410 |       0.9053 |       0.789  |  0.1163 |   0.044  |    0.1904 |    0.002  |   0.148  |
| ClinVarHQ  | burial              | exposed        | AlphaMissense |        410 |       0.9053 |       0.8323 |  0.073  |   0.0004 |    0.1459 |    0.0475 |   1      |
| ClinVarHQ  | domain              | in domain      | REVEL         |        396 |       0.8893 |       0.7856 |  0.1037 |   0.031  |    0.1821 |    0.0056 |   0.3864 |
| ClinVarHQ  | domain              | in domain      | AlphaMissense |        396 |       0.8893 |       0.7531 |  0.1361 |   0.065  |    0.2122 |    0.0003 |   0.0249 |
| ClinVarHQ  | domain              | outside domain | REVEL         |        258 |       0.8473 |       0.8112 |  0.0361 |  -0.0558 |    0.1336 |    0.4522 |   1      |
| ClinVarHQ  | domain              | outside domain | AlphaMissense |        258 |       0.8473 |       0.816  |  0.0313 |  -0.0632 |    0.1349 |    0.5361 |   1      |
| ClinVarHQ  | secondary_structure | C              | REVEL         |        231 |       0.9076 |       0.8282 |  0.0793 |  -0.0109 |    0.1758 |    0.0983 |   1      |
| ClinVarHQ  | secondary_structure | C              | AlphaMissense |        231 |       0.9076 |       0.8863 |  0.0212 |  -0.0611 |    0.1041 |    0.5849 |   1      |
| ClinVarHQ  | secondary_structure | E              | REVEL         |         98 |       0.8055 |       0.821  | -0.0155 |  -0.1508 |    0.1247 |    0.8331 |   1      |
| ClinVarHQ  | secondary_structure | E              | AlphaMissense |         98 |       0.8055 |       0.6743 |  0.1311 |  -0.0443 |    0.3154 |    0.163  |   1      |
| ClinVarHQ  | secondary_structure | H              | REVEL         |        262 |       0.897  |       0.7391 |  0.1579 |   0.0713 |    0.2503 |    0.0007 |   0.0546 |
| ClinVarHQ  | secondary_structure | H              | AlphaMissense |        262 |       0.897  |       0.7316 |  0.1654 |   0.0834 |    0.2569 |    0.0004 |   0.0328 |
| ClinVarHQ  | secondary_structure | T              | REVEL         |         63 |       0.8517 |       1      | -0.1483 |  -0.2502 |   -0.032  |    0.0115 |   0.7244 |
| ClinVarHQ  | secondary_structure | T              | AlphaMissense |         63 |       0.8517 |       0.8792 | -0.0275 |  -0.1429 |    0.0888 |    0.7436 |   1      |
| ProteinGym | plddt_bin           | 50-70          | REVEL         |         72 |       0.5087 |       0.8874 | -0.3787 |  -0.5822 |   -0.1938 |    0.0004 |   0.0328 |
| ProteinGym | plddt_bin           | 50-70          | AlphaMissense |         72 |       0.5087 |       0.7617 | -0.2529 |  -0.4766 |   -0.0321 |    0.0245 |   1      |
| ProteinGym | plddt_bin           | 70-90          | REVEL         |        332 |       0.519  |       0.6864 | -0.1674 |  -0.2669 |   -0.0672 |    0.0009 |   0.0693 |
| ProteinGym | plddt_bin           | 70-90          | AlphaMissense |        332 |       0.519  |       0.7245 | -0.2055 |  -0.3008 |   -0.1121 |    0.0001 |   0.0096 |
| ProteinGym | plddt_bin           | <50            | REVEL         |        369 |       0.2789 |       0.4426 | -0.1638 |  -0.4167 |    0.1004 |    0.2137 |   1      |
| ProteinGym | plddt_bin           | <50            | AlphaMissense |        369 |       0.2789 |       0.4472 | -0.1683 |  -0.3804 |    0.0496 |    0.1225 |   1      |
| ProteinGym | plddt_bin           | >90            | REVEL         |        648 |       0.6242 |       0.6645 | -0.0403 |  -0.1171 |    0.0359 |    0.3041 |   1      |
| ProteinGym | plddt_bin           | >90            | AlphaMissense |        648 |       0.6242 |       0.6523 | -0.0282 |  -0.1016 |    0.0436 |    0.4489 |   1      |
| ProteinGym | burial              | buried         | REVEL         |        470 |       0.4304 |       0.6036 | -0.1732 |  -0.2945 |   -0.0558 |    0.0039 |   0.2769 |
| ProteinGym | burial              | buried         | AlphaMissense |        470 |       0.4304 |       0.5477 | -0.1173 |  -0.2233 |   -0.0113 |    0.0307 |   1      |
| ProteinGym | burial              | exposed        | REVEL         |        951 |       0.654  |       0.7234 | -0.0694 |  -0.1246 |   -0.0147 |    0.0144 |   0.8783 |
| ProteinGym | burial              | exposed        | AlphaMissense |        951 |       0.654  |       0.7482 | -0.0942 |  -0.1487 |   -0.0372 |    0.0015 |   0.1125 |
| ProteinGym | domain              | in domain      | REVEL         |        828 |       0.6359 |       0.7093 | -0.0734 |  -0.1334 |   -0.014  |    0.016  |   0.9439 |
| ProteinGym | domain              | in domain      | AlphaMissense |        828 |       0.6359 |       0.7115 | -0.0756 |  -0.1334 |   -0.0162 |    0.0122 |   0.7563 |
| ProteinGym | domain              | outside domain | REVEL         |        593 |       0.5757 |       0.675  | -0.0992 |  -0.1893 |   -0.006  |    0.0332 |   1      |
| ProteinGym | domain              | outside domain | AlphaMissense |        593 |       0.5757 |       0.6604 | -0.0846 |  -0.1716 |    0.0045 |    0.0612 |   1      |
| ProteinGym | secondary_structure | C              | REVEL         |        564 |       0.7345 |       0.7825 | -0.048  |  -0.1174 |    0.0223 |    0.1767 |   1      |
| ProteinGym | secondary_structure | C              | AlphaMissense |        564 |       0.7345 |       0.769  | -0.0345 |  -0.1032 |    0.0353 |    0.3287 |   1      |
| ProteinGym | secondary_structure | E              | REVEL         |        182 |       0.5517 |       0.7152 | -0.1635 |  -0.29   |   -0.0421 |    0.0101 |   0.6564 |
| ProteinGym | secondary_structure | E              | AlphaMissense |        182 |       0.5517 |       0.6454 | -0.0937 |  -0.2347 |    0.0461 |    0.1973 |   1      |
| ProteinGym | secondary_structure | H              | REVEL         |        551 |       0.6358 |       0.7042 | -0.0684 |  -0.1407 |    0.0048 |    0.0652 |   1      |
| ProteinGym | secondary_structure | H              | AlphaMissense |        551 |       0.6358 |       0.7143 | -0.0785 |  -0.1445 |   -0.0129 |    0.0194 |   1      |
| ProteinGym | secondary_structure | T              | REVEL         |        124 |       0.4747 |       0.7015 | -0.2269 |  -0.4024 |   -0.055  |    0.0102 |   0.6564 |
| ProteinGym | secondary_structure | T              | AlphaMissense |        124 |       0.4747 |       0.7784 | -0.3037 |  -0.4675 |   -0.1408 |    0.0004 |   0.0328 |
| UniProt    | plddt_bin           | 50-70          | REVEL         |         88 |       0.4352 |       0.8152 | -0.3799 |  -0.6014 |   -0.1642 |    0.0006 |   0.0474 |
| UniProt    | plddt_bin           | 50-70          | AlphaMissense |         88 |       0.4352 |       0.5338 | -0.0985 |  -0.3217 |    0.1349 |    0.3915 |   1      |
| UniProt    | plddt_bin           | 70-90          | REVEL         |        272 |       0.4274 |       0.6765 | -0.249  |  -0.3662 |   -0.1358 |    0.0002 |   0.017  |
| UniProt    | plddt_bin           | 70-90          | AlphaMissense |        272 |       0.4274 |       0.5406 | -0.1131 |  -0.2259 |   -0.0009 |    0.0489 |   1      |
| UniProt    | plddt_bin           | <50            | REVEL         |        235 |       0.3861 |       0.5429 | -0.1568 |  -0.3523 |    0.0423 |    0.1198 |   1      |
| UniProt    | plddt_bin           | <50            | AlphaMissense |        235 |       0.3861 |       0.2695 |  0.1166 |  -0.0464 |    0.287  |    0.1732 |   1      |
| UniProt    | plddt_bin           | >90            | REVEL         |        701 |       0.4985 |       0.6633 | -0.1648 |  -0.2363 |   -0.0926 |    0.0001 |   0.0096 |
| UniProt    | plddt_bin           | >90            | AlphaMissense |        701 |       0.4985 |       0.4913 |  0.0072 |  -0.064  |    0.0801 |    0.8356 |   1      |
| UniProt    | burial              | buried         | REVEL         |        528 |       0.3638 |       0.6036 | -0.2399 |  -0.3392 |   -0.1412 |    0.0001 |   0.0096 |
| UniProt    | burial              | buried         | AlphaMissense |        528 |       0.3638 |       0.406  | -0.0422 |  -0.1356 |    0.0548 |    0.3858 |   1      |
| UniProt    | burial              | exposed        | REVEL         |        768 |       0.5301 |       0.7008 | -0.1707 |  -0.2384 |   -0.1038 |    0.0001 |   0.0096 |
| UniProt    | burial              | exposed        | AlphaMissense |        768 |       0.5301 |       0.5295 |  0.0006 |  -0.0678 |    0.0672 |    0.9855 |   1      |
| UniProt    | domain              | in domain      | REVEL         |        821 |       0.4829 |       0.6615 | -0.1786 |  -0.2434 |   -0.1125 |    0.0001 |   0.0096 |
| UniProt    | domain              | in domain      | AlphaMissense |        821 |       0.4829 |       0.5066 | -0.0237 |  -0.0882 |    0.0388 |    0.4636 |   1      |
| UniProt    | domain              | outside domain | REVEL         |        475 |       0.5661 |       0.7389 | -0.1729 |  -0.2604 |   -0.0875 |    0.0001 |   0.0096 |
| UniProt    | domain              | outside domain | AlphaMissense |        475 |       0.5661 |       0.556  |  0.0101 |  -0.076  |    0.0955 |    0.8098 |   1      |
| UniProt    | secondary_structure | C              | REVEL         |        459 |       0.5872 |       0.7418 | -0.1545 |  -0.2295 |   -0.0813 |    0.0001 |   0.0096 |
| UniProt    | secondary_structure | C              | AlphaMissense |        459 |       0.5872 |       0.591  | -0.0038 |  -0.0822 |    0.0726 |    0.9192 |   1      |
| UniProt    | secondary_structure | E              | REVEL         |        237 |       0.5492 |       0.5741 | -0.0249 |  -0.1394 |    0.0893 |    0.676  |   1      |
| UniProt    | secondary_structure | E              | AlphaMissense |        237 |       0.5492 |       0.4776 |  0.0716 |  -0.0481 |    0.1914 |    0.2459 |   1      |
| UniProt    | secondary_structure | H              | REVEL         |        482 |       0.4961 |       0.71   | -0.2139 |  -0.2982 |   -0.128  |    0.0001 |   0.0096 |
| UniProt    | secondary_structure | H              | AlphaMissense |        482 |       0.4961 |       0.5144 | -0.0183 |  -0.0968 |    0.0617 |    0.6647 |   1      |
| UniProt    | secondary_structure | T              | REVEL         |        118 |       0.4425 |       0.7469 | -0.3043 |  -0.4859 |   -0.1257 |    0.0011 |   0.0836 |
| UniProt    | secondary_structure | T              | AlphaMissense |        118 |       0.4425 |       0.5726 | -0.1301 |  -0.302  |    0.0403 |    0.1383 |   1      |
