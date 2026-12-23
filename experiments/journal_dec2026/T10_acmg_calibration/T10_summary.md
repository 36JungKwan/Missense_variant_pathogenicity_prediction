# T10 - ACMG/AMP evidence strengths and calibration

Validation prevalence 0.1908; prior 0.0441; lr+ targets from Pejaver et al. 2022 Table 1.

## Score thresholds granted on validation (bootstrap one-sided 95% bound)

`censored = True` marks a tier whose threshold has no variant of the opposite class
beyond it on validation, so its likelihood ratio is a lower bound only and the tier
should not be claimed.

| tier           |   lr_target |   threshold | direction   |     lr_point |     lr_bound |   n_opposite_class_beyond | censored   | granted   |
|:---------------|------------:|------------:|:------------|-------------:|-------------:|--------------------------:|:-----------|:----------|
| PP3_Supporting |      2.406  |      0.6897 | >=          |  3.9489      |  2.5751      |                       364 | False      | True      |
| PP3_Moderate   |      5.79   |      0.8907 | >=          |  7.2261      |  5.9304      |                       164 | False      | True      |
| PP3_Strong     |     33.53   |      0.9812 | >=          | 49.9542      | 33.6035      |                        39 | False      | True      |
| PP3_VeryStrong |   1124      |      0.9956 | >=          |  4.24139e+06 |  4.24139e+06 |                         0 | True       | True      |
| BP4_Supporting |      0.4156 |      0.1678 | <=          |  0.246       |  0.3982      |                        80 | False      | True      |
| BP4_Moderate   |      0.1727 |      0.0964 | <=          |  0.1089      |  0.1645      |                        46 | False      | True      |
| BP4_Strong     |      0.0298 |      0.0188 | <=          |  0.0118      |  0.0248      |                        11 | False      | True      |
| BP4_VeryStrong |      0.0009 |      0.0024 | <=          |  0           |  0           |                         0 | True       | True      |

## Share of cohort in each evidence tier

|                                        |   BP4_VeryStrong |   BP4_Strong |   BP4_Moderate |   BP4_Supporting |   indeterminate |   PP3_Supporting |   PP3_Moderate |   PP3_Strong |   PP3_VeryStrong |
|:---------------------------------------|-----------------:|-------------:|---------------:|-----------------:|----------------:|-----------------:|---------------:|-------------:|-----------------:|
| ('ClinVarHQ', 'REVEL (Pejaver 2022)')  |         nan      |       0.0171 |         0.2859 |           0.0953 |          0.1394 |           0.0967 |         0.2048 |       0.1607 |         nan      |
| ('ClinVarHQ', 'TriMVPP')               |           0.0583 |       0.2717 |         0.1024 |           0.0327 |          0.0797 |           0.0484 |         0.0996 |       0.2831 |           0.0242 |
| ('ProteinGym', 'REVEL (Pejaver 2022)') |         nan      |       0.0109 |         0.2622 |           0.1114 |          0.1963 |           0.0904 |         0.2058 |       0.123  |         nan      |
| ('ProteinGym', 'TriMVPP')              |           0.0163 |       0.0951 |         0.087  |           0.0523 |          0.2052 |           0.0795 |         0.1304 |       0.2921 |           0.0421 |
| ('Test', 'REVEL (Pejaver 2022)')       |           0.0031 |       0.0517 |         0.492  |           0.0979 |          0.1206 |           0.0559 |         0.1117 |       0.0669 |         nan      |
| ('Test', 'TriMVPP')                    |           0.0284 |       0.2594 |         0.2304 |           0.0683 |          0.1439 |           0.0409 |         0.0628 |       0.1514 |           0.0146 |
| ('UniProt', 'REVEL (Pejaver 2022)')    |           0.0008 |       0.0188 |         0.3106 |           0.0848 |          0.1658 |           0.1058 |         0.2086 |       0.105  |         nan      |
| ('UniProt', 'TriMVPP')                 |           0.0165 |       0.0923 |         0.1065 |           0.0608 |          0.2071 |           0.084  |         0.1575 |       0.2551 |           0.0203 |

## Observed pathogenic rate inside each tier

|                                        |   BP4_VeryStrong |   BP4_Strong |   BP4_Moderate |   BP4_Supporting |   indeterminate |   PP3_Supporting |   PP3_Moderate |   PP3_Strong |   PP3_VeryStrong |
|:---------------------------------------|-----------------:|-------------:|---------------:|-----------------:|----------------:|-----------------:|---------------:|-------------:|-----------------:|
| ('ClinVarHQ', 'REVEL (Pejaver 2022)')  |         nan      |       0      |         0.005  |           0.0597 |          0.3469 |           0.8529 |         0.9653 |       0.9912 |         nan      |
| ('ClinVarHQ', 'TriMVPP')               |           0      |       0      |         0.0833 |           0.0435 |          0.4643 |           0.9706 |         0.9571 |       0.995  |           1      |
| ('ProteinGym', 'REVEL (Pejaver 2022)') |         nan      |       0      |         0.0285 |           0.061  |          0.3287 |           0.7444 |         0.9142 |       0.9945 |         nan      |
| ('ProteinGym', 'TriMVPP')              |           0      |       0.0143 |         0.0781 |           0.039  |          0.1623 |           0.3162 |         0.6198 |       0.907  |           1      |
| ('Test', 'REVEL (Pejaver 2022)')       |           0      |       0      |         0.013  |           0.0821 |          0.3537 |           0.7947 |         0.9383 |       0.9804 |         nan      |
| ('Test', 'TriMVPP')                    |           0      |       0.0038 |         0.0192 |           0.0361 |          0.1722 |           0.5663 |         0.859  |       0.9751 |           1      |
| ('UniProt', 'REVEL (Pejaver 2022)')    |           0      |       0      |         0.0411 |           0.2212 |          0.5249 |           0.8227 |         0.9137 |       0.9714 |         nan      |
| ('UniProt', 'TriMVPP')                 |           0.1364 |       0.187  |         0.2254 |           0.1235 |          0.2572 |           0.5714 |         0.6952 |       0.8588 |           0.8519 |

## Probability calibration

| dataset    | model            |   Brier |   ECE_15bin |   mean_probability |   observed_rate |
|:-----------|:-----------------|--------:|------------:|-------------------:|----------------:|
| Validation | TriMVPP raw      |  0.0493 |      0.0546 |             0.2454 |          0.1908 |
| Validation | TriMVPP isotonic |  0.0398 |      0      |             0.1908 |          0.1908 |
| Test       | TriMVPP raw      |  0.057  |      0.0587 |             0.3308 |          0.272  |
| Test       | TriMVPP isotonic |  0.0479 |      0.0099 |             0.2664 |          0.272  |
| ClinVarHQ  | TriMVPP raw      |  0.0364 |      0.0185 |             0.4829 |          0.495  |
| ClinVarHQ  | TriMVPP isotonic |  0.0503 |      0.0677 |             0.4273 |          0.495  |
| ProteinGym | TriMVPP raw      |  0.1525 |      0.1603 |             0.6095 |          0.4565 |
| ProteinGym | TriMVPP isotonic |  0.1186 |      0.0752 |             0.5167 |          0.4565 |
| UniProt    | TriMVPP raw      |  0.2007 |      0.1733 |             0.5895 |          0.4981 |
| UniProt    | TriMVPP isotonic |  0.1825 |      0.1187 |             0.4884 |          0.4981 |
