# Proposal: a fraud detection database, rebuilt so its numbers can be checked

## The question

Can a fraud database flag card fraud with plain SQL rules, and how close do those rules get to a trained model?

## Where this starts

The FTEC 6310 project asked for a fraud detection database: use case, sequence and data-flow diagrams, an ERD, the tables, and SQL queries that find suspicious transactions. My submitted report covered the design and gave model results (logistic regression 91% recall at 6% precision; XGBoost 88% recall at 85% precision), but kept no code or query output. Nothing in it can be traced, so this rebuild produces the numbers and checks them.

## Plan

1. Build the database in SQLite from the schema in `sql/schema.sql`: the eight components the brief lists plus alert and disposition tables. Load the 284,807 transactions of the ULB credit card dataset. The dataset has no card, cardholder or merchant identifiers, so those tables are created but left empty rather than filled with made-up rows.
2. Split by time: first 60% train, next 20% validation, last 20% test.
3. SQL rules: one lower-tail threshold per PCA component, set on train, combined as "k of n flags"; k chosen on validation. An amount rule as a second baseline.
4. Models: balanced logistic regression and gradient boosting, cut-off chosen on validation.
5. Score everything once on test: precision, recall, F1, average precision, alerts per 1,000 transactions, and fraud dollars caught. Write the alerts back into the database's alert table.
6. Notebook, README with the diagrams, model card, research log and project page, every number from `reports/results.json`.

## Risks

- The PCA features hide what each column means, so a rule on V14 is a rule on an anonymous number. I say so wherever a rule is described.
- The data cover two days in September 2013. Fraud patterns drift, and nothing here tests that.
