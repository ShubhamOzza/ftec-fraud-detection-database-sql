# Research log

Each entry matches one commit.

## 1. Starting point and pre-registration

The FTEC 6310 project (Fall 2025) asked for a fraud detection database: use case, sequence and data-flow diagrams, an ERD, the tables, and SQL queries that find suspicious card transactions. I submitted a Word report on 1 December 2025; two earlier drafts are in the same folder. The report described the schema in prose and gave model results on SMOTE-balanced data (logistic regression 91% recall at 6% precision; XGBoost 88% recall at 85% precision). I kept no code, query or output, so those numbers cannot be traced. The report also never ran a SQL query against the data. The drafts and the professor's brief stay local.

Before building anything I committed `config.yaml`: the data file and its checksum, a 60 / 20 / 20 time split, the six components for the SQL rules and how their thresholds and k are chosen, the two models and their settings, the cut-off rule, two baselines and six claims. All six claims are blind: no query or model had been run on this data in this project.

## 2. The database, the run and the write-up

`sql/schema.sql` creates the twelve tables. The card, cardholder, merchant, merchant category and issuer tables stay empty: the publisher removed every identifier, and I chose not to invent rows. The loader checks the file's SHA-256, sorts by time, splits, and inserts 284,807 rows.

The first run: the SQL rule (2 of 6 components) reaches test F1 0.62, logistic regression 0.79 and gradient boosting 0.78 with validation cut-offs. Four of six claims hold. Boosting's recall (0.72) misses my 0.75, and the rule catches only 38% of fraud dollars against the half I expected.

Because the test set has only 75 frauds, I added a bootstrap over test transactions after the first run. It is labelled as an addition in the notebook and README. Boosting beats the SQL rule in nearly every resample; the two models cannot be told apart.

The balanced logistic regression at a 0.5 cut-off gives 89% recall at 3% precision with 2,501 alerts, the same shape as the submitted report's numbers. I think the report used that cut-off. The XGBoost recall of 88% does not reproduce on a time split; my guess is that the report used a random split, but with no code left I cannot check.
