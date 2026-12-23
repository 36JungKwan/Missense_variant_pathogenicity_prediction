# D3 - choosing the primary model

Thresholds: Full ensemble 0.687626, Drop_AF 0.626030 (mean of the five stored validation thresholds), REVEL >= 0.50, AlphaMissense > 0.564. CIs are 2,000-resample stratified percentile intervals.

## MCC on the full cohorts

| model         |   Test |   ClinVarHQ |   ProteinGym |   UniProt |
|:--------------|-------:|------------:|-------------:|----------:|
| Full          | 0.8402 |      0.8946 |       0.6652 |    0.5458 |
| Drop_AF       | 0.7541 |      0.7387 |       0.7039 |    0.544  |
| REVEL         | 0.8148 |      0.8275 |       0.7471 |    0.7154 |
| AlphaMissense | 0.7904 |      0.8032 |       0.7358 |    0.56   |

## MCC on the subsets disjoint from Held-out Test

| model         |   ProteinGym |   UniProt |
|:--------------|-------------:|----------:|
| Full          |       0.6287 |    0.3965 |
| Drop_AF       |       0.7521 |    0.4224 |
| REVEL         |       0.7153 |    0.6276 |
| AlphaMissense |       0.7454 |    0.4189 |

## Every metric, with CI on MCC

| dataset    | subset             | model         |    n |   n_positive |    MCC |   MCC_ci_low |   MCC_ci_high |   Sensitivity |   Specificity |   AUROC |   AUPRC | source     |
|:-----------|:-------------------|:--------------|-----:|-------------:|-------:|-------------:|--------------:|--------------:|--------------:|--------:|--------:|:-----------|
| Test       | all                | Full          | 6095 |         1658 | 0.8402 |       0.8249 |        0.8553 |        0.8806 |        0.9579 |  0.9746 |  0.948  | recomputed |
| Test       | all                | Drop_AF       | 6095 |         1658 | 0.7541 |       0.7352 |        0.7727 |        0.8004 |        0.9425 |  0.956  |  0.8987 | recomputed |
| Test       | all                | REVEL         | 6095 |         1658 | 0.8148 |       0.799  |        0.8306 |        0.8709 |        0.947  |  0.9691 |  0.9305 | recomputed |
| Test       | all                | AlphaMissense | 6095 |         1658 | 0.7904 |       0.7725 |        0.808  |        0.8148 |        0.9572 |  0.9686 |  0.9233 | recomputed |
| ClinVarHQ  | all                | Full          |  703 |          348 | 0.8946 |       0.8606 |        0.9245 |        0.9052 |        0.9859 |  0.9905 |  0.9905 | recomputed |
| ClinVarHQ  | all                | Drop_AF       |  703 |          348 | 0.7387 |       0.6899 |        0.7885 |        0.8477 |        0.8901 |  0.9481 |  0.9375 | recomputed |
| ClinVarHQ  | all                | REVEL         |  703 |          348 | 0.8275 |       0.7854 |        0.8667 |        0.9368 |        0.8901 |  0.977  |  0.9738 | recomputed |
| ClinVarHQ  | all                | AlphaMissense |  703 |          348 | 0.8032 |       0.7621 |        0.844  |        0.8592 |        0.9408 |  0.9621 |  0.9545 | recomputed |
| ProteinGym | all                | Full          | 1472 |          672 | 0.6652 |       0.6294 |        0.7005 |        0.9062 |        0.7588 |  0.9253 |  0.9164 | recomputed |
| ProteinGym | all                | Drop_AF       | 1472 |          672 | 0.7039 |       0.6681 |        0.7425 |        0.8274 |        0.875  |  0.9318 |  0.916  | recomputed |
| ProteinGym | all                | REVEL         | 1472 |          672 | 0.7471 |       0.7131 |        0.7791 |        0.8973 |        0.8525 |  0.9459 |  0.9393 | recomputed |
| ProteinGym | all                | AlphaMissense | 1472 |          672 | 0.7358 |       0.7008 |        0.7714 |        0.8229 |        0.9075 |  0.9395 |  0.9285 | recomputed |
| ProteinGym | disjoint_from_test | Full          |  783 |          330 | 0.6287 |       0.5848 |        0.6723 |        0.9697 |        0.6512 |  0.9473 |  0.9347 | recomputed |
| ProteinGym | disjoint_from_test | Drop_AF       |  783 |          330 | 0.7521 |       0.7076 |        0.7971 |        0.8879 |        0.8698 |  0.9465 |  0.9329 | recomputed |
| ProteinGym | disjoint_from_test | REVEL         |  783 |          330 | 0.7153 |       0.6662 |        0.7634 |        0.8788 |        0.8433 |  0.9385 |  0.9274 | recomputed |
| ProteinGym | disjoint_from_test | AlphaMissense |  783 |          330 | 0.7454 |       0.6957 |        0.793  |        0.8424 |        0.9007 |  0.9341 |  0.913  | recomputed |
| UniProt    | all                | Full          | 1333 |          664 | 0.5458 |       0.498  |        0.5892 |        0.7907 |        0.7549 |  0.8162 |  0.8016 | recomputed |
| UniProt    | all                | Drop_AF       | 1333 |          664 | 0.544  |       0.4987 |        0.589  |        0.7304 |        0.8117 |  0.8465 |  0.8308 | recomputed |
| UniProt    | all                | REVEL         | 1333 |          664 | 0.7154 |       0.6791 |        0.7518 |        0.8389 |        0.8759 |  0.9316 |  0.9199 | recomputed |
| UniProt    | all                | AlphaMissense | 1333 |          664 | 0.56   |       0.5182 |        0.6026 |        0.6943 |        0.858  |  0.8573 |  0.8475 | recomputed |
| UniProt    | disjoint_from_test | Full          |  883 |          262 | 0.3965 |       0.3338 |        0.4583 |        0.6756 |        0.7456 |  0.7319 |  0.5638 | recomputed |
| UniProt    | disjoint_from_test | Drop_AF       |  883 |          262 | 0.4224 |       0.3579 |        0.4874 |        0.6183 |        0.8116 |  0.7815 |  0.6204 | recomputed |
| UniProt    | disjoint_from_test | REVEL         |  883 |          262 | 0.6276 |       0.5719 |        0.6837 |        0.7557 |        0.8792 |  0.9078 |  0.784  | recomputed |
| UniProt    | disjoint_from_test | AlphaMissense |  883 |          262 | 0.4189 |       0.3511 |        0.4856 |        0.542  |        0.8599 |  0.7787 |  0.636  | recomputed |

## Sensitivity on pathogenic variants with gnomADe AF > 0.0001

Group sizes: ClinVarHQ n = 10, ProteinGym n = 10, Test n = 30, UniProt n = 48. The two ten-variant groups are indicative only.

| model         |   ClinVarHQ |   ProteinGym |   Test |   UniProt |
|:--------------|------------:|-------------:|-------:|----------:|
| Full          |         0.2 |          0.2 | 0.1667 |    0.0417 |
| Drop_AF       |         0.9 |          0.9 | 0.7333 |    0.3958 |
| REVEL         |         0.9 |          0.8 | 0.6667 |    0.6667 |
| AlphaMissense |         0.8 |          0.6 | 0.5667 |    0.3542 |

## PTEN DMS (expanded cohort, experimentally measured labels)

| Assay     |   N_SNVs | Model          |    rho |   ci_low |   ci_high |
|:----------|---------:|:---------------|-------:|---------:|----------:|
| abundance |      698 | Full TriMVPP   | 0.4865 |   0.413  |    0.5555 |
| abundance |      698 | Drop_AF        | 0.4919 |   0.4116 |    0.5607 |
| abundance |      698 | AF-dropout 0.8 | 0.4919 |   0.4118 |    0.56   |
| abundance |      698 | REVEL          | 0.4641 |   0.387  |    0.5376 |
| abundance |      698 | AlphaMissense  | 0.4937 |   0.4144 |    0.5723 |
| activity  |      929 | Full TriMVPP   | 0.4012 |   0.329  |    0.4671 |
| activity  |      929 | Drop_AF        | 0.4119 |   0.3366 |    0.4769 |
| activity  |      929 | AF-dropout 0.8 | 0.4105 |   0.3359 |    0.4777 |
| activity  |      929 | REVEL          | 0.4044 |   0.3312 |    0.4727 |
| activity  |      929 | AlphaMissense  | 0.4476 |   0.3704 |    0.5158 |

## AF-dropout grid - carried over from notebook 23, not recomputed here

| dataset    | scenario    |   Full |   AF-dropout 0.8 |   AF-dropout 0.9 |   Drop_AF |
|:-----------|:------------|-------:|-----------------:|-----------------:|----------:|
| Test       | observed AF | 0.8343 |           0.8221 |           0.8219 |    0.7456 |
| Test       | AF set to 0 | 0.6465 |           0.6969 |           0.704  |    0.7456 |
| ProteinGym | observed AF | 0.682  |           0.6977 |           0.7028 |    0.6958 |
| ProteinGym | AF set to 0 | 0.6161 |           0.6709 |           0.6707 |    0.6958 |
| ClinVarHQ  | observed AF | 0.8845 |           0.8404 |           0.8503 |    0.7189 |

Per-variant AF-dropout predictions are on the training machine (`23_af_dropout_study` output `test_predictions.csv`). Copy that file to fill the AF-dropout rows of the tables above with the same CIs and paired tests.
