# Dataset inputs

Download datasets directly from their providers and follow the access conditions.

| Dataset | Access | Files used by the loader |
| --- | --- | --- |
| IEEE-CIS | https://www.kaggle.com/competitions/ieee-fraud-detection/data | train_transaction.csv and optional train_identity.csv |
| Bank Account Fraud | https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 | Base.csv |
| Home Credit | https://www.kaggle.com/competitions/home-credit-default-risk/data | application_train.csv |

The loader expects the listed files directly inside the supplied dataset directory.
For IEEE-CIS, include train_identity.csv to use the identity merge.
Changing the available input files changes the feature representation.
Raw datasets and individual prediction archives are distributed separately from this repository.
