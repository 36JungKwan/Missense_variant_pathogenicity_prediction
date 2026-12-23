# R3 - independence of the evaluation cohorts

## Pairwise overlap between cohorts and splits

| cohort_a   | cohort_b   |    n_a |   n_b |   shared_variants |   share_of_b |   shared_positions |   position_share_of_b |   shared_genes |   gene_share_of_b |   label_agreement_on_shared |
|:-----------|:-----------|-------:|------:|------------------:|-------------:|-------------------:|----------------------:|---------------:|------------------:|----------------------------:|
| train1     | train2     | 104385 | 67990 |             67990 |       1      |              61465 |                1      |           2340 |            1      |                      1      |
| train1     | train3     | 104385 | 23208 |             23208 |       1      |              21568 |                1      |           2340 |            1      |                      1      |
| train2     | train3     |  67990 | 23208 |             23208 |       1      |              21568 |                1      |           2340 |            1      |                      1      |
| Test       | ClinVarHQ  |   6095 |   703 |               662 |       0.9417 |                614 |                0.9534 |            238 |            1      |                      1      |
| Test       | ProteinGym |   6095 |  1472 |               689 |       0.4681 |               1166 |                0.853  |            172 |            0.9885 |                      1      |
| Test       | UniProt    |   6095 |  1333 |               450 |       0.3376 |                499 |                0.3838 |            430 |            0.9227 |                      0.9756 |
| ClinVarHQ  | ProteinGym |    703 |  1472 |               164 |       0.1114 |                276 |                0.2019 |            123 |            0.7069 |                      1      |
| ClinVarHQ  | UniProt    |    703 |  1333 |               116 |       0.087  |                137 |                0.1054 |            162 |            0.3476 |                      0.9655 |
| ProteinGym | UniProt    |   1472 |  1333 |               103 |       0.0773 |                226 |                0.1738 |            137 |            0.294  |                      0.9806 |

## Each benchmark against the training splits and the held-out test set

| cohort     |    n |   in_training_variants |   in_training_positions |   in_training_genes |   in_test_variants |
|:-----------|-----:|-----------------------:|------------------------:|--------------------:|-------------------:|
| Test       | 6095 |                      0 |                       0 |                   0 |               6095 |
| ClinVarHQ  |  703 |                      0 |                       0 |                   0 |                662 |
| ProteinGym | 1472 |                      0 |                       0 |                   0 |                689 |
| UniProt    | 1333 |                      0 |                       0 |                   0 |                450 |

## Proteins homologous to a training protein (>= 30% identity)

| cohort     |   pairs |   genes |   max_identity |
|:-----------|--------:|--------:|---------------:|
| ClinVarHQ  |     108 |      59 |         0.9505 |
| ProteinGym |     102 |      49 |         0.8416 |
| Test       |     420 |     211 |         0.7624 |
| UniProt    |     239 |     117 |         0.9109 |

## Headline metrics on independent subsets

| dataset    | subset                      |    n |   n_positive |   n_negative |      MCC |   Sensitivity |   Specificity |    AUROC |    AUPRC |
|:-----------|:----------------------------|-----:|-------------:|-------------:|---------:|--------------:|--------------:|---------:|---------:|
| Test       | all                         | 6095 |         1658 |         4437 |   0.8402 |        0.8806 |        0.9579 |   0.9746 |   0.948  |
| Test       | no_homologous_protein       | 3863 |          902 |         2961 |   0.8329 |        0.8714 |        0.9612 |   0.9733 |   0.9345 |
| ClinVarHQ  | all                         |  703 |          348 |          355 |   0.8946 |        0.9052 |        0.9859 |   0.9905 |   0.9905 |
| ClinVarHQ  | disjoint_from_test          |   41 |           41 |            0 | nan      |      nan      |      nan      | nan      | nan      |
| ClinVarHQ  | no_homologous_protein       |  391 |          189 |          202 |   0.91   |        0.9153 |        0.9901 |   0.9952 |   0.995  |
| ClinVarHQ  | disjoint_and_non_homologous |   14 |           14 |            0 | nan      |      nan      |      nan      | nan      | nan      |
| ProteinGym | all                         | 1472 |          672 |          800 |   0.6652 |        0.9062 |        0.7588 |   0.9253 |   0.9164 |
| ProteinGym | disjoint_from_test          |  783 |          330 |          453 |   0.6287 |        0.9697 |        0.6512 |   0.9473 |   0.9347 |
| ProteinGym | no_homologous_protein       |  817 |          330 |          487 |   0.6091 |        0.897  |        0.7228 |   0.9174 |   0.8936 |
| ProteinGym | disjoint_and_non_homologous |  471 |          171 |          300 |   0.5775 |        0.9591 |        0.6333 |   0.9446 |   0.9212 |
| UniProt    | all                         | 1333 |          664 |          669 |   0.5458 |        0.7907 |        0.7549 |   0.8162 |   0.8016 |
| UniProt    | disjoint_from_test          |  883 |          262 |          621 |   0.3965 |        0.6756 |        0.7456 |   0.7319 |   0.5638 |
| UniProt    | no_homologous_protein       |  887 |          438 |          449 |   0.5186 |        0.7854 |        0.7327 |   0.8014 |   0.7879 |
| UniProt    | disjoint_and_non_homologous |  623 |          197 |          426 |   0.3799 |        0.6751 |        0.7254 |   0.7257 |   0.5843 |
