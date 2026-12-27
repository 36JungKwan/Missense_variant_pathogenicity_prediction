# T6 - what the embeddings already encode

Ridge fitted on train3 (23,208 variants), scored on val (13,701). Features per branch: reference, alternate and their difference. Alpha chosen by 3-fold CV on train3 only, over 23 values from 0.01 to 1e+09.

## Alpha grid

All 66 fits chose an alpha strictly inside [0.01, 1e+09], so each selected alpha is an optimum rather than a boundary.

## R^2 on Validation (held-out chromosomes)

| target                     |    DNA |   DNA+Protein |   Protein |
|:---------------------------|-------:|--------------:|----------:|
| AF                         |  0.003 |         0.011 |     0.009 |
| GERP++_NR                  |  0.173 |         0.212 |     0.124 |
| GERP++_RS                  | -0.145 |         0.114 |     0.086 |
| GERP_92_mammals            | -0.143 |         0.157 |     0.125 |
| SpliceAI_pred_DP_AG        |  0.023 |         0.025 |    -0.006 |
| SpliceAI_pred_DP_AL        |  0.045 |         0.046 |    -0.001 |
| SpliceAI_pred_DP_DG        |  0.008 |         0.006 |    -0.001 |
| SpliceAI_pred_DP_DL        |  0.019 |         0.023 |    -0.003 |
| SpliceAI_pred_DS_AG        |  0.006 |         0.01  |     0.01  |
| SpliceAI_pred_DS_AL        |  0.013 |         0.013 |     0.004 |
| SpliceAI_pred_DS_DG        | -0.006 |        -0.019 |    -0.02  |
| SpliceAI_pred_DS_DL        |  0     |        -0.001 |    -0.003 |
| SpliceAI_pred_DS_max       |  0.01  |         0.015 |     0.004 |
| gnomADe_AF                 |  0.002 |         0.009 |     0.008 |
| log10_AF                   | -0.021 |         0.024 |     0.018 |
| log10_gnomADe_AF           | -0.033 |         0.062 |     0.069 |
| phastCons100way_vertebrate | -0.078 |         0.269 |     0.254 |
| phastCons17way_primate     | -0.097 |         0.197 |     0.146 |
| phastCons470way_mammalian  | -0.131 |         0.195 |     0.174 |
| phyloP100way_vertebrate    | -0.143 |         0.431 |     0.4   |
| phyloP17way_primate        | -0.115 |         0.057 |     0.052 |
| phyloP470way_mammalian     | -0.133 |         0.283 |     0.234 |

## R^2 cross-validated inside train3 (training chromosomes)

| target                     |   DNA |   DNA+Protein |   Protein |
|:---------------------------|------:|--------------:|----------:|
| AF                         | 0.003 |         0.027 |     0.029 |
| GERP++_NR                  | 0.337 |         0.383 |     0.281 |
| GERP++_RS                  | 0.076 |         0.236 |     0.214 |
| GERP_92_mammals            | 0.082 |         0.258 |     0.231 |
| SpliceAI_pred_DP_AG        | 0.04  |         0.042 |     0.005 |
| SpliceAI_pred_DP_AL        | 0.063 |         0.063 |     0.012 |
| SpliceAI_pred_DP_DG        | 0.015 |         0.017 |     0.004 |
| SpliceAI_pred_DP_DL        | 0.045 |         0.046 |     0.01  |
| SpliceAI_pred_DS_AG        | 0.01  |         0.013 |     0.006 |
| SpliceAI_pred_DS_AL        | 0.021 |         0.027 |     0.01  |
| SpliceAI_pred_DS_DG        | 0.021 |         0.03  |     0.012 |
| SpliceAI_pred_DS_DL        | 0.011 |         0.015 |     0.007 |
| SpliceAI_pred_DS_max       | 0.027 |         0.041 |     0.019 |
| gnomADe_AF                 | 0.002 |         0.024 |     0.026 |
| log10_AF                   | 0.018 |         0.178 |     0.183 |
| log10_gnomADe_AF           | 0.036 |         0.266 |     0.272 |
| phastCons100way_vertebrate | 0.077 |         0.305 |     0.301 |
| phastCons17way_primate     | 0.109 |         0.284 |     0.253 |
| phastCons470way_mammalian  | 0.05  |         0.242 |     0.231 |
| phyloP100way_vertebrate    | 0.157 |         0.514 |     0.471 |
| phyloP17way_primate        | 0.044 |         0.146 |     0.132 |
| phyloP470way_mammalian     | 0.171 |         0.425 |     0.331 |

## Generalisation gap (in-split minus Validation)

| target                     |   DNA |   DNA+Protein |   Protein |
|:---------------------------|------:|--------------:|----------:|
| AF                         | 0     |         0.016 |     0.02  |
| GERP++_NR                  | 0.164 |         0.171 |     0.157 |
| GERP++_RS                  | 0.221 |         0.122 |     0.128 |
| GERP_92_mammals            | 0.225 |         0.101 |     0.107 |
| SpliceAI_pred_DP_AG        | 0.018 |         0.018 |     0.01  |
| SpliceAI_pred_DP_AL        | 0.018 |         0.017 |     0.014 |
| SpliceAI_pred_DP_DG        | 0.006 |         0.011 |     0.005 |
| SpliceAI_pred_DP_DL        | 0.026 |         0.023 |     0.013 |
| SpliceAI_pred_DS_AG        | 0.004 |         0.003 |    -0.004 |
| SpliceAI_pred_DS_AL        | 0.009 |         0.014 |     0.006 |
| SpliceAI_pred_DS_DG        | 0.027 |         0.049 |     0.032 |
| SpliceAI_pred_DS_DL        | 0.011 |         0.016 |     0.01  |
| SpliceAI_pred_DS_max       | 0.017 |         0.026 |     0.016 |
| gnomADe_AF                 | 0     |         0.015 |     0.018 |
| log10_AF                   | 0.039 |         0.154 |     0.166 |
| log10_gnomADe_AF           | 0.07  |         0.204 |     0.203 |
| phastCons100way_vertebrate | 0.155 |         0.036 |     0.047 |
| phastCons17way_primate     | 0.205 |         0.087 |     0.107 |
| phastCons470way_mammalian  | 0.181 |         0.046 |     0.057 |
| phyloP100way_vertebrate    | 0.3   |         0.083 |     0.071 |
| phyloP17way_primate        | 0.159 |         0.089 |     0.08  |
| phyloP470way_mammalian     | 0.303 |         0.142 |     0.097 |

## Linear CKA between the DNA and the protein branch

| representation   |     n |    cka |
|:-----------------|------:|-------:|
| ref              | 10000 | 0.0932 |
| alt              | 10000 | 0.0855 |
| delta            | 10000 | 0.112  |

A high R^2 on Validation means the tabular feature is largely recoverable from the embedding, so supplying it separately duplicates information the branch already carries. The two R^2 tables must be read together: a target with a positive in-split R^2 and a negative Validation R^2 is one the embedding does encode within the training chromosomes but in a way that does not transfer across the chromosome split, which is a different finding from a target the embedding does not encode at all. A CKA near 1 means the two branches span nearly the same subspace.
