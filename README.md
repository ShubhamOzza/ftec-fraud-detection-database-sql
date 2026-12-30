# Can a fraud database catch card fraud with plain SQL rules?

The project for FTEC 6310 Financial Information and Analytics (UT Dallas MS FinTech, Fall 2025) asked for a fraud detection database system: use case, sequence and data-flow diagrams, an ERD, the tables, and SQL queries that find suspicious credit card transactions. My submitted report designed the system in prose and gave model results with no code behind them. This rebuild builds the database, loads 284,807 real transactions, learns fraud rules in SQL, compares them with two models on a time split, and writes the alerts back into the database.

Full write-up with every query and table: [`notebooks/Fraud_Detection_Database.ipynb`](notebooks/Fraud_Detection_Database.ipynb) (project page: [shubhamozza.github.io/ftec-fraud-detection-database-sql](https://shubhamozza.github.io/ftec-fraud-detection-database-sql/)).

## The story in one minute

1. The data are two days of European card transactions from September 2013: 284,807 rows, 492 frauds (0.173%). Card, cardholder and merchant identifiers were removed by the publisher, and 28 of the features are anonymous principal components.
2. I split by time: train on the first 60%, choose settings on the next 20%, and test once on the last 20% (75 frauds).
3. A SQL rule, "at least 2 of six components in their extreme low tail", catches 51% of test fraud with 81% of alerts correct, at 0.83 alerts per thousand transactions.
4. Gradient boosting catches 72% at 86% precision. Its F1 beats the rule's by 0.16 (bootstrap 95% interval 0.06 to 0.26). Logistic regression with a tuned cut-off does as well as boosting.
5. The submitted report's logistic result (91% recall, 6% precision) is what the 0.5 cut-off gives: here 2,501 alerts for 75 frauds. Its XGBoost recall of 88% does not reproduce on a time split.

## What I changed from the submitted report

| | Submitted report | This version | Why |
|---|---|---|---|
| Database | described in prose | built from `sql/schema.sql`, all rows loaded | the brief asks for a working schema |
| Fraud queries | none | rules learned and run in SQL; alerts, outcomes and a compliance row written back | the brief's core task |
| Split | not stated | by time, 60 / 20 / 20 | tomorrow's fraud is judged with yesterday's data |
| Imbalance | SMOTE | class weights and a cut-off chosen on validation | no synthetic rows needed |
| Baselines | none | approve everything; top 1% of amounts | a model needs something to beat |
| Uncertainty | none | bootstrap intervals on test F1 | only 75 test frauds |

## Results

Test set, last 20% of transactions by time:

| Method | Precision | Recall | F1 | Average precision | Alerts per 1,000 | Fraud dollars caught |
|---|---|---|---|---|---|---|
| Approve everything | 0.00 | 0.00 | 0.00 |  | 0.00 | 0% |
| SQL: top 1% of amounts | 0.00 | 0.03 | 0.01 |  | 8.64 | 34% |
| SQL: 2 of 6 PCA flags | 0.81 | 0.51 | 0.62 |  | 0.83 | 38% |
| Logistic regression, cut-off 0.5 | 0.03 | 0.89 | 0.05 | 0.748 | 43.91 | 70% |
| Logistic regression, validation cut-off | 0.96 | 0.67 | 0.79 | 0.748 | 0.91 | 60% |
| Gradient boosting, cut-off 0.5 | 0.87 | 0.69 | 0.77 | 0.774 | 1.05 | 62% |
| Gradient boosting, validation cut-off | 0.86 | 0.72 | 0.78 | 0.774 | 1.11 | 65% |

![Precision against recall on test](figures/fig2_precision_recall.png)

The submitted numbers next to the nearest settings here:

| Model | Submitted report (recall / precision) | This rebuild, test (recall / precision) |
|---|---|---|
| Logistic regression | 91% / 6% | 89% / 3% (cut-off 0.5) |
| XGBoost (report) / gradient boosting (here) | 88% / 85% | 72% / 86% (validation cut-off) |

## The database

The diagrams below are drawn from `sql/schema.sql`, which is the database the run builds.

### Entity relationship diagram

```mermaid
erDiagram
    CARD_ISSUER ||--o{ CARD : issues
    CARDHOLDER ||--o{ CARD : holds
    CARD ||--o{ TXN : "is used in"
    MERCHANT_CATEGORY ||--o{ MERCHANT : classifies
    MERCHANT ||--o{ TXN : receives
    TXN ||--o{ FRAUD_ALERT : raises
    FRAUD_RULE ||--o{ FRAUD_ALERT : "fires (source)"
    FRAUD_ALERT ||--o| DISPOSITION : "is resolved by"
    APP_USER ||--o{ DISPOSITION : decides
    APP_ROLE ||--o{ APP_USER : grants
    TXN {
        int txn_id PK
        int card_id FK
        int merchant_id FK
        real time_s
        real amount
        real V1_to_V28
        int is_fraud
        text split
    }
    FRAUD_ALERT {
        int alert_id PK
        int txn_id FK
        text source
        real score
    }
    DISPOSITION {
        int alert_id PK
        int decided_by FK
        text outcome
    }
    COMPLIANCE_REPORT {
        int report_id PK
        real period_start
        real period_end
        int n_alerts
        int n_confirmed
        real fraud_amount
    }
```

Rows in each table after the run. The identity tables are empty because the dataset has no identifiers, and I did not invent any:

| Table | Rows after the run |
|---|---|
| card_issuer | 0 |
| cardholder | 0 |
| card | 0 |
| merchant_category | 0 |
| merchant | 0 |
| txn | 284,807 |
| fraud_rule | 2 |
| fraud_alert | 162 |
| app_role | 3 |
| app_user | 0 |
| disposition | 63 |
| compliance_report | 1 |

### Use cases

```mermaid
flowchart LR
    analyst([Fraud analyst])
    admin([Rule administrator])
    auditor([Auditor])
    feed([Card network feed])
    feed --> U1[Record transaction]
    U1 --> U2[Score transaction: SQL rules and model]
    U2 --> U3[Raise alert]
    analyst --> U4[Review alert queue]
    analyst --> U5[Record disposition]
    admin --> U6[Edit rule thresholds]
    auditor --> U7[Run compliance report]
    U4 --> U5
```

### Sequence of one alert

```mermaid
sequenceDiagram
    participant Feed as Card network
    participant DB as Database (txn)
    participant Rules as SQL rule / model
    participant Alerts as fraud_alert
    participant Analyst
    participant Report as compliance_report
    Feed->>DB: INSERT transaction
    DB->>Rules: score the new row
    Rules-->>Alerts: INSERT alert if the rule fires or the score passes the cut-off
    Analyst->>Alerts: SELECT open alerts by score
    Analyst->>Alerts: INSERT disposition (confirmed or false positive)
    Report->>Alerts: count alerts and confirmed fraud for the period
```

### Data flow

```mermaid
flowchart LR
    csv[(creditcard.csv)] -->|load, checksum, time split| txn[(txn)]
    txn -->|training rows| learn[Learn thresholds and fit models]
    learn --> rule[(fraud_rule)]
    txn -->|test rows| score[Score]
    rule --> score
    score --> alert[(fraud_alert)]
    alert --> disp[(disposition)]
    disp --> comp[(compliance_report)]
```

## Claims I registered before running anything

| Claim | Statement | Blind | Result |
|---|---|---|---|
| c1 | Balanced logistic regression at a 0.5 cut-off has test recall of at least 0.85 and precision of at most 0.10, the pattern the submitted report gave (91% and 6%) | yes | holds |
| c2 | Gradient boosting at the validation-chosen cut-off reaches test precision of at least 0.80 and recall of at least 0.75 (the report gave 85% and 88% for XGBoost) | yes | fails |
| c3 | The best SQL rule set reaches test F1 of at least 0.60 | yes | holds |
| c4 | Gradient boosting beats the best SQL rule set on test F1 by at least 0.10 | yes | holds |
| c5 | Gradient boosting has a higher test average precision than logistic regression | yes | holds |
| c6 | The best SQL rule set catches at least half of the test fraud by dollar amount | yes | fails |

4 of 6 hold, all of them blind. Boosting's recall fell short of my prediction, and the SQL rule catches only 38% of fraud dollars because it misses the large frauds.

## Changes after pre-registration

One addition and no changes: bootstrap intervals on test F1, added after the first run because the test set has only 75 frauds.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/Fraud_Detection_Database.ipynb` | the write-up: every query and model run live against the database |
| `sql/schema.sql` | the database: twelve tables, keys, checks and the three roles |
| `src/fraud/` | load and split, SQL rules, models, the scoring run, figures |
| `config.yaml` | every setting and claim, committed before the first run |
| `paper/targets.json` | the numbers from my submitted report and the brief's component list |
| `reports/results.json` | everything the run produced |
| `tests/` | unit tests of the rule metrics and the loader, and sync tests for the documents |
| `HISTORY.md`, `docs/proposal.md`, `MODEL_CARD.md` | research log, plan, and what the rules and models are for |

## How to run it

```bash
pip install -r requirements.txt
# put creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) in data/
PYTHONPATH=src python -m fraud.run_all        # database, rules, models, alerts, results.json, figures
python tools/render.py                        # README.md and docs/index.html
python tools/make_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/Fraud_Detection_Database.ipynb
PYTHONPATH=src python -m pytest tests
```

## Limitations

- No card or merchant identifiers, so no per-card rules such as transaction velocity.
- The components are anonymous, so a rule on V14 cannot be explained in business terms.
- Two days of data: nothing here measures how fast rules or models go stale.
- The dispositions come from the dataset's labels, standing in for analyst decisions.

## Links

- Data: [Kaggle, mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Portfolio: [shubhamozza.github.io/shubhamoza.github.io](https://shubhamozza.github.io/shubhamoza.github.io/)
