# Model card: SQL fraud rules and models on the ULB card transactions

This card describes the fraud rules and models in this repository, what they were tested on, and where they should not be trusted. The numbers behind each statement are in `README.md` and the notebook.

## What it is

Three detectors that write to the same `fraud_alert` table. A SQL rule flags a transaction when at least k of six anonymised components (V14, V17, V12, V10, V16, V3) fall below thresholds learned on the training rows; k is chosen on validation. A logistic regression with balanced class weights and a histogram gradient boosting model score every transaction from the 28 components, the log amount and the hour; each model's cut-off is the one with the best F1 on validation. An amount rule (top 1% of amounts) is kept as a baseline.

## Intended use

- Teaching: how a fraud database stores rules, alerts and analyst decisions, and how SQL rules compare with models.
- A baseline for work on the same public dataset.

## Out of scope

- Production fraud screening. The rules and models were fitted on two days of 2013 data from one issuer.
- Explaining a decision to a customer or regulator. The components are anonymous principal components.
- Per-card or per-merchant rules. The data have no identifiers.

## Data

The ULB Machine Learning Group's credit card dataset (Kaggle mlg-ulb/creditcardfraud): 284,807 transactions over 48 hours, 492 of them fraud. The file is checked against a registered SHA-256 before loading. No synthetic rows are used; class imbalance is handled with class weights and the cut-off.

## Evaluation

A time split (60% train, 20% validation, 20% test), one scoring on test, precision, recall, F1, average precision, alerts per thousand transactions and the share of fraud dollars caught, with bootstrap intervals on F1. Six claims were committed before the first run.

## Limitations

- The test set has 75 frauds, so F1 intervals are wide and the two models cannot be told apart.
- Fraud patterns drift; nothing here measures how fast.
- The dispositions in the database come from the dataset's labels, not from analysts.
