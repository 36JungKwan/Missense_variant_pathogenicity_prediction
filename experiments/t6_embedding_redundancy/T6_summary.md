# T6 - what the embeddings already encode

Ridge fitted on train3 (23,208 variants), scored on val (13,701). Features per branch: reference, alternate and their difference. Alpha chosen by 3-fold CV on train3 only.

## R^2 on Validation

| target                     |    DNA |   DNA+Protein |   Protein |
|:---------------------------|-------:|--------------:|----------:|
| AF                         | -0.034 |        -0.047 |    -0.012 |
| GERP++_NR                  |  0.168 |         0.2   |     0.124 |
| GERP++_RS                  | -0.147 |         0.111 |     0.091 |
| GERP_92_mammals            | -0.151 |         0.142 |     0.125 |
| SpliceAI_pred_DP_AG        |  0.003 |        -0.029 |    -0.037 |
| SpliceAI_pred_DP_AL        |  0.028 |        -0     |    -0.034 |
| SpliceAI_pred_DP_DG        | -0.021 |        -0.049 |    -0.03  |
| SpliceAI_pred_DP_DL        | -0.002 |        -0.03  |    -0.034 |
| SpliceAI_pred_DS_AG        | -0.044 |        -0.08  |    -0.035 |
| SpliceAI_pred_DS_AL        | -0.043 |        -0.09  |    -0.045 |
| SpliceAI_pred_DS_DG        | -0.117 |        -0.204 |    -0.1   |
| SpliceAI_pred_DS_DL        | -0.066 |        -0.118 |    -0.055 |
| SpliceAI_pred_DS_max       | -0.058 |        -0.112 |    -0.054 |
| gnomADe_AF                 | -0.034 |        -0.049 |    -0.015 |
| log10_AF                   | -0.05  |        -0.023 |     0.003 |
| log10_gnomADe_AF           | -0.062 |         0.03  |     0.054 |
| phastCons100way_vertebrate | -0.079 |         0.262 |     0.259 |
| phastCons17way_primate     | -0.1   |         0.191 |     0.149 |
| phastCons470way_mammalian  | -0.131 |         0.193 |     0.182 |
| phyloP100way_vertebrate    | -0.148 |         0.42  |     0.4   |
| phyloP17way_primate        | -0.109 |         0.071 |     0.058 |
| phyloP470way_mammalian     | -0.133 |         0.279 |     0.234 |

## Linear CKA between the DNA and the protein branch

| representation   |     n |    cka |
|:-----------------|------:|-------:|
| ref              | 10000 | 0.0932 |
| alt              | 10000 | 0.0855 |
| delta            | 10000 | 0.112  |

A high R^2 means the tabular feature is largely recoverable from the embedding, so supplying it separately duplicates information the branch already carries. A CKA near 1 means the two branches span nearly the same subspace.
