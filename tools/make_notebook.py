"""Write notebooks/Fraud_Detection_Database.ipynb (executed afterwards with nbconvert).

The notebook queries the SQLite database built by `python -m fraud.run_all`, recomputes the rules and models live, and
checks them against reports/results.json. Prose numbers are {{tokens}} rendered by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Fraud_Detection_Database.ipynb"

CELLS = [
("md", """# Can a fraud database catch card fraud with plain SQL rules?

The project for FTEC 6310 Financial Information and Analytics (UT Dallas, Fall 2025) asked for a fraud detection
database system: use case, sequence and data-flow diagrams, an entity relationship diagram, the tables, and SQL queries
that pick out suspicious credit card transactions. My submitted report designed the system and gave model results,
but kept no code or query output, so none of its numbers could be checked. This notebook rebuilds the project so that
every number comes from a query or a model run here.

Short version. A rule written in SQL, "flag a transaction when at least {{results.rules.k}} of six anonymised
components are in their extreme low tail", catches {{results.test.sql_rules.recall:.0%}} of the fraud in the last
fifth of the data with {{results.test.sql_rules.precision:.0%}} of its alerts correct. A trained model does better:
gradient boosting catches {{results.test.boosting_cut.recall:.0%}} at {{results.test.boosting_cut.precision:.0%}}
precision, and its F1 is {{results.prose.f1_gap_boost_vs_rules:.2f}} higher (bootstrap 95% interval
{{results.bootstrap.boost_minus_rules_ci.0:.2f}} to {{results.bootstrap.boost_minus_rules_ci.1:.2f}}). A plain logistic
regression with a well-chosen cut-off does as well as boosting. The submitted report's logistic result (91% recall at
6% precision) is what you get by leaving the cut-off at 0.5: {{results.test.logistic_050.flagged:,}} alerts for
{{results.test.logistic_050.positives}} frauds.

Main results.

* {{results.profile.n:,}} transactions over {{results.profile.hours_covered:.0f}} hours, {{results.profile.fraud}} of
  them fraud ({{results.profile.share:.3%}}). The database holds them in a `txn` table next to the card, cardholder,
  merchant, issuer, alert, disposition, role and compliance tables the brief lists.
* Split by time: train on the first 60%, choose settings on the next 20%, test once on the last 20%
  ({{results.profile.by_split.test.n:,}} transactions, {{results.profile.by_split.test.fraud}} frauds).
* Test F1: SQL rule {{results.test.sql_rules.f1:.2f}}, logistic regression {{results.test.logistic_cut.f1:.2f}},
  gradient boosting {{results.test.boosting_cut.f1:.2f}}. Average precision: logistic
  {{results.models.logistic.test_ap:.3f}}, boosting {{results.models.boosting.test_ap:.3f}}.
* The amount rule (flag the top 1% of amounts) is close to useless: {{results.test.amount_rule.tp}} frauds among
  {{results.test.amount_rule.flagged}} alerts.
* {{results.prose.n_hold}} of the {{results.prose.n_claims}} claims I registered before running anything hold. The two
  that fail: boosting misses the recall I predicted, and the SQL rule catches only
  {{results.test.sql_rules.dollar_recall:.0%}} of the fraud dollars."""),

("md", """## 0. Setup

The code is in `src/fraud/`. `python -m fraud.run_all` builds `data/fraud.db` from `sql/schema.sql` and the CSV, learns
the rules, fits the models, writes the alerts back into the database and saves `reports/results.json`. This cell opens
the database and the stored results, and defines three helpers: one shows a stored table, one a stored figure, and one
checks that a number computed here equals the stored one."""),

("code", """import json, sqlite3, sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from fraud import models as M, rules as R
from fraud.config import load_config

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
con = sqlite3.connect(ROOT / cfg["data"]["database"])
sql = lambda q: pd.read_sql_query(q, con)
pd.set_option("display.width", 170)
pd.set_option("display.max_colwidth", None)

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(name):
    display(Image(str(ROOT / "figures" / name)))

def same(a, b, tol=1e-9):
    assert np.isclose(a, b, rtol=tol, atol=tol), (a, b)"""),

("md", """## 1. The assignment, and where I left off

The brief, in my words:

1. design a database for a fraud detection system, with use case, sequence and data-flow diagrams, an ERD and the
   tables; the components it suggests are cardholders, cards, merchants, merchant categories, transactions, compliance
   and reporting, card issuers, and user roles and permissions;
2. create the schema and load it from the data provided;
3. query the data to find possible fraud, and report the findings with charts.

My submitted report (1 December 2025) did the design in prose and reported a modelling exercise: on SMOTE-balanced
data, logistic regression reached {{targets.submitted.logistic_recall:.0%}} recall at
{{targets.submitted.logistic_precision:.0%}} precision and XGBoost {{targets.submitted.xgboost_recall:.0%}} recall at
{{targets.submitted.xgboost_precision:.0%}} precision. I kept no code, no query and no output, so I cannot tell which
rows those numbers were measured on. The report never ran a SQL query against the data either, which was the core of
the brief. This is what I changed and why:

| | Submitted report | This version | Why |
|---|---|---|---|
| Database | described in prose | built from `sql/schema.sql` and loaded with all {{results.profile.n:,}} rows | the brief asks for a working schema |
| Fraud queries | none | rules learned and run in SQL, alerts written to a `fraud_alert` table | the brief's core task |
| Split | not stated | by time, 60 / 20 / 20 | a fraud system judges tomorrow's transactions with yesterday's data |
| Class imbalance | SMOTE | class weights for logistic regression; none for boosting; cut-off chosen on validation | SMOTE is not needed when the cut-off is tuned, and it creates synthetic rows |
| Cut-off | not stated | best F1 on validation, and 0.5 shown too | the cut-off decides precision and recall |
| Baselines | none | approve everything; flag the top 1% of amounts | a model needs something to beat |
| Uncertainty | none | bootstrap intervals on test F1 | only {{results.profile.by_split.test.fraud}} test frauds |"""),

("md", """## 2. Design choices

| Choice | What I did | Why |
|---|---|---|
| Database engine | SQLite | runs anywhere with no server; the schema is standard SQL and moves to SQL Server or MySQL with type changes only |
| Card, cardholder and merchant tables | created, left empty | the dataset strips every identifier for privacy, and filling them with invented people would be fake data |
| Split | first 60% of transactions by time for training, next 20% for validation, last 20% for test | no future transaction ever informs a past decision |
| Rule thresholds | for each of six components, the training quantile (0.1% to 10%) with the best training F1 | a rule an analyst can read and a DBA can run |
| Which components | V14, V17, V12, V10, V16, V3 | the three my submitted report named, plus V10, V16 and V3, all fixed in the config before the run |
| Combining rules | flag when at least k of the six fire; k chosen on validation | one extreme value can be noise; two rarely are |
| Models | logistic regression (balanced weights) and histogram gradient boosting | a linear baseline and a non-linear model |
| Model features | V1 to V28, log(1 + amount), hour of day | everything the data offer |
| Cut-off | best F1 on validation | precision and recall matter equally for an alert queue |
| Metrics | precision, recall, F1, average precision, alerts per 1,000, share of fraud dollars caught | accuracy is useless at 0.17% fraud; analysts care about alert volume and losses |"""),

("md", """## 3. Data: what is in the file

The data are the ULB Machine Learning Group's credit card transactions: two days of September 2013 from European
cardholders. Each row has the seconds since the first transaction, the amount, 28 principal components of the original
features (V1 to V28, anonymised, so nobody outside the bank knows what they measure) and the fraud label. The loader
checks the file's SHA-256 against the one registered in `config.yaml` before building the database. This query counts
rows and frauds in each split."""),

("code", """prof = sql('''SELECT split, COUNT(*) AS n, SUM(is_fraud) AS fraud, ROUND(100.0 * SUM(is_fraud) / COUNT(*), 3) AS fraud_pct,
                     MIN(time_s) / 3600 AS first_hour, MAX(time_s) / 3600 AS last_hour
              FROM txn GROUP BY split ORDER BY first_hour''')
same(prof.n.sum(), res["profile"]["n"]); same(prof.fraud.sum(), res["profile"]["fraud"])
prof"""),

("md", """Fraud is {{results.profile.share:.3%}} of all rows: {{results.profile.by_split.train.share:.3%}} in train,
{{results.profile.by_split.validation.share:.3%}} in validation and {{results.profile.by_split.test.share:.3%}} in test.
The rate changes over time, which a time split exposes and a shuffled split would hide. A model that approves every
transaction is {{results.profile.share:.3%}} wrong, so accuracy says nothing here.

Two more facts from the profile: {{results.profile.zero_amount.0:,}} transactions have an amount of zero
({{results.profile.zero_amount.1}} of them fraud, likely card checks), and {{results.profile.duplicates:,}} rows repeat
another row's time, amount and first two components. I keep both, since a real feed would contain them too."""),

("code", """amt = sql('''SELECT CASE is_fraud WHEN 1 THEN 'fraud' ELSE 'legitimate' END AS label,
                    COUNT(*) AS n, ROUND(AVG(amount), 2) AS mean_amount, MAX(amount) AS max_amount
             FROM txn GROUP BY is_fraud''')
amt"""),

("md", """Fraudulent transactions are smaller at the median ({{results.profile.amount.fraud.median:.2f}} against
{{results.profile.amount.legit.median:.2f}}) but larger on average ({{results.profile.amount.fraud.mean:.2f}} against
{{results.profile.amount.legit.mean:.2f}}), and the largest fraud is {{results.profile.amount.fraud.max:,.2f}}. So a
rule on large amounts will miss most fraud. The hours tell a clearer story:"""),

("code", """fig("fig1_by_hour.png")"""),

("md", """Most transactions happen in the day, but the share that is fraud peaks in the early hours, when few
legitimate customers are buying. "Hour" here is the time since the first transaction modulo 24, since the data do not
say what clock time the first one was."""),

("md", """## 4. The database

The schema (`sql/schema.sql`) has the eight components the brief lists, plus `fraud_rule`, `fraud_alert` and
`disposition`, which the fraud workflow needs: a rule fires, an alert is stored, an analyst decides. Card numbers are
stored only as a hash, since PCI DSS requires stored card numbers to be unreadable. The ERD and the use case, sequence and data-flow diagrams are in the
README, drawn from this schema. This query lists every table with its row count after the run."""),

("code", """tables = sql("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid").name
counts = pd.DataFrame({"table": tables, "rows": [con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables]})
counts"""),

("md", """The `txn` table holds all {{results.profile.n:,}} transactions. `card`, `cardholder`, `merchant`,
`merchant_category` and `card_issuer` are empty: the dataset removed every identifier, and I would rather leave a table
empty than fill it with invented people. Their foreign keys in `txn` are NULL. `app_role` holds the three roles
(analyst, rule administrator, auditor), and the alert, disposition and compliance tables are filled by the scoring run
in Section 8."""),

("md", """## 5. SQL rules

For each of the six components I search the training rows for the lower-tail cut-off that gives the best F1, using only
SQL: an `ORDER BY ... LIMIT 1 OFFSET` query finds each quantile, and a `SUM(CASE ...)` query counts the hits. These are
the chosen thresholds and how each rule does alone on train:"""),

("code", """th = pd.DataFrame(res["rules"]["thresholds"]).T[["q", "threshold", "precision", "recall", "f1"]]
th.round(3)"""),

("md", """Each component on its own flags a fraction of a percent of training rows. V17 is the strongest single rule
(F1 {{results.rules.thresholds.V17.f1:.2f}} on train) and V3 the weakest ({{results.rules.thresholds.V3.f1:.2f}}). The
next step combines them: flag a transaction when at least k of the six fire, with k chosen on validation."""),

("code", """ks = pd.DataFrame({k: {"train F1": v["train"]["f1"], "validation F1": v["validation"]["f1"],
                      "validation precision": v["validation"]["precision"], "validation recall": v["validation"]["recall"]}
                   for k, v in res["rules"]["k_search"].items()}).T
ks.index.name = "k"
ks.round(3)"""),

("md", """k = {{results.rules.k}} has the best validation F1 ({{results.rules.k_search.2.validation.f1:.2f}}). With k = 1
the rule fires too often, and with larger k it misses most fraud. The final rule, exactly as stored in the `fraud_rule`
table and run on the test rows:"""),

("code", """rule_sql = res["rules"]["sql"]
print(rule_sql)
live = R.metrics(R.counts(con, rule_sql, "test"))
same(live["f1"], res["test"]["sql_rules"]["f1"])
pd.Series(live)[["tp", "flagged", "positives", "precision", "recall", "f1", "alerts_per_1000", "dollar_recall"]]"""),

("md", """On test the rule raises {{results.test.sql_rules.flagged}} alerts, {{results.test.sql_rules.tp}} of them real
fraud, out of {{results.test.sql_rules.positives}} frauds: precision {{results.test.sql_rules.precision:.2f}}, recall
{{results.test.sql_rules.recall:.2f}}. That is less than one alert per thousand transactions, a queue a small team can
work. It catches only {{results.test.sql_rules.dollar_recall:.0%}} of the fraud dollars, because the large frauds it
misses are not extreme on these components."""),

("md", """## 6. Models

Two models on the same features and split. Logistic regression with balanced class weights is the linear baseline,
the model my report used. Histogram gradient boosting is the non-linear one; it stands in for XGBoost, which this
environment does not have installed, and uses the same idea. Each model's cut-off is the one with the best F1 on
validation. Refitting both takes about a minute."""),

("code", """df = M.frame(con)
fitted = M.fit(cfg, df)
ev = M.evaluate(fitted, df)
for name in ("logistic", "boosting"):
    same(ev[name]["test_ap"], res["models"][name]["test_ap"], tol=1e-6)
    same(ev[name]["cut"], res["models"][name]["cut"], tol=1e-6)
pd.DataFrame({k: {"validation cut-off": v["cut"], "validation AP": v["val_ap"], "test AP": v["test_ap"]}
              for k, v in ev.items()}).T.round(4)"""),

("md", """The refit matches the stored run. Gradient boosting stopped after {{results.models.boosting.n_iter}} trees.
Average precision, which scores the whole ranking rather than one cut-off, is
{{results.models.logistic.test_ap:.3f}} for logistic regression and {{results.models.boosting.test_ap:.3f}} for
boosting on test, close to each other. The logistic cut-off is {{results.models.logistic.cut:.6f}}: with balanced
weights the model's probabilities are pushed far up, so the useful cut-off sits very near one."""),

("md", """## 7. Test results

Every method scored once on the {{results.profile.by_split.test.n:,}} test transactions:"""),

("code", """tab("results")"""),

("code", """fig("fig2_precision_recall.png")"""),

("md", """Reading the table and the chart together:

* Approving everything catches nothing, and the amount rule is barely better: {{results.test.amount_rule.tp}} frauds
  among {{results.test.amount_rule.flagged}} alerts, although those {{results.test.amount_rule.tp}} carry
  {{results.test.amount_rule.dollar_recall:.0%}} of the fraud dollars.
* The SQL rule sits below both model curves: at its recall the models are more precise.
* With tuned cut-offs the two models are close: F1 {{results.test.logistic_cut.f1:.2f}} for logistic regression and
  {{results.test.boosting_cut.f1:.2f}} for boosting. Boosting finds more fraud
  ({{results.test.boosting_cut.recall:.0%}} against {{results.test.logistic_cut.recall:.0%}}) at slightly lower
  precision.
* Balanced logistic regression at a cut-off of 0.5 flags {{results.test.logistic_050.flagged:,}} transactions
  ({{results.test.logistic_050.alerts_per_1000:.0f}} per thousand) to catch {{results.test.logistic_050.tp}} frauds.
  That is the submitted report's pattern, and it would bury an analyst team.

How sure can I be with {{results.profile.by_split.test.fraud}} test frauds? A bootstrap over the test transactions
({{results.bootstrap.n:,}} resamples, added after the first run) gives these 95% intervals for F1:"""),

("code", """pd.DataFrame(res["bootstrap"]["f1_ci"], index=["2.5%", "97.5%"]).T.round(3)"""),

("md", """The intervals are wide, and the two models' intervals overlap almost completely. Boosting
beats the SQL rule in {{results.bootstrap.boost_minus_rules_share_positive:.1%}} of resamples, with an F1 gain of
{{results.bootstrap.boost_minus_rules_ci.0:.2f}} to {{results.bootstrap.boost_minus_rules_ci.1:.2f}}. So the model
beats the rule, and the two models cannot be told apart on this test set."""),

("md", """## 8. The alerts in the database

The scoring run writes each method's test alerts into `fraud_alert`, records an outcome for each boosting alert in
`disposition` (from the confirmed label, standing in for an analyst's decision) and adds one row to
`compliance_report`. These are the queries an analyst and an auditor would run."""),

("code", """sql('''SELECT a.source, COUNT(*) AS alerts, SUM(t.is_fraud) AS confirmed, ROUND(SUM(t.amount), 2) AS amount_flagged
       FROM fraud_alert a JOIN txn t USING (txn_id) GROUP BY a.source''')"""),

("code", """sql('''SELECT d.outcome, COUNT(*) AS n, ROUND(AVG(a.score), 3) AS mean_score
       FROM disposition d JOIN fraud_alert a USING (alert_id) GROUP BY d.outcome''')"""),

("code", """sql("SELECT n_txn, n_alerts, n_confirmed, ROUND(fraud_amount, 2) AS fraud_amount FROM compliance_report")"""),

("md", """The compliance row says the test period had {{results.profile.by_split.test.n:,}} transactions,
{{results.test.boosting_cut.flagged}} boosting alerts and {{results.test.boosting_cut.tp}} confirmed frauds. The README's
sequence diagram shows how one alert moves from rule to analyst to report."""),

("md", """## 9. The submitted numbers

The submitted report's results next to the nearest settings here:"""),

("code", """tab("submitted")"""),

("md", """The logistic result has the same shape as the report's: recall near 90%, precision a few percent. That is what
a balanced model gives at a 0.5 cut-off, so I think the report used that cut-off. The boosting result does not match:
on this time split it reaches {{results.test.boosting_cut.recall:.0%}} recall, not 88%. My best guess is that the
report scored a random split, where training and test rows come from the same hours and the score is easier. With no
code left, I cannot check that."""),

("md", """## 10. The registered claims

I wrote six claims into `config.yaml` and committed them before building the database or running any query. All six
are blind."""),

("code", """tab("claims")"""),

("md", """{{results.prose.n_hold}} of {{results.prose.n_claims}} hold. Claim c2 fails on recall: boosting catches
{{results.test.boosting_cut.recall:.0%}} of test fraud, below the 75% I predicted, though its precision
({{results.test.boosting_cut.precision:.0%}}) passes. Claim c6 fails because the SQL rule misses the large frauds:
{{results.test.sql_rules.dollar_recall:.0%}} of fraud dollars against the half I expected."""),

("md", """## 11. Re-evaluation

### What the rebuild settles

- The database exists, loads the data and stores rules, alerts, outcomes and a compliance report.
- SQL alone gets an F1 of {{results.test.sql_rules.f1:.2f}} with an alert rate under one per thousand.
- A model beats the SQL rule, and the gap is larger than the test-set noise.
- The submitted logistic result is reproducible in shape and comes from the 0.5 cut-off.

### What it does not settle

- Whether boosting beats logistic regression. Their test F1 intervals overlap.
- Anything about cardholders or merchants. The dataset has no identifiers, so per-card velocity rules (many transactions
  on one card in a short time) cannot be built from it.
- Drift. Two days of data cannot show how fast a rule goes stale.

### What I got wrong in the submitted report

- It never queried the data in SQL, which was the brief's main task.
- Its model numbers have no code behind them, and the XGBoost recall does not reproduce on a time split.
- It called the components that separate fraud "V14, V17 and V12" without saying they are anonymous PCA outputs, so
  nothing can be said about what they mean.

### Against my proposal

| Proposal step | Status |
|---|---|
| Build and load the database | done; identity tables left empty, as planned |
| Time split | done |
| SQL rules and amount rule | done |
| Logistic regression and boosting with a validation cut-off | done |
| Score once on test, write alerts back | done |
| Notebook, README with diagrams, model card, log, project page | done |

### Changes after pre-registration

One addition: the bootstrap intervals in Section 7, added after the first run because the test set has only
{{results.profile.by_split.test.fraud}} frauds. No setting, threshold rule or claim changed.

### If I took this further

- Use a dataset with card and merchant identifiers to build velocity rules (many transactions on one card in an hour).
- Score each alert by expected loss (amount times fraud probability) rather than F1.
- Retrain on a rolling window and measure how fast each method degrades."""),

("md", """## 12. Wrap up

Can a fraud database catch card fraud with plain SQL rules? Partly. A readable rule on six components, learned and run
in SQL, catches {{results.test.sql_rules.recall:.0%}} of the test fraud with {{results.test.sql_rules.precision:.0%}} of its
alerts correct and {{results.test.sql_rules.alerts_per_1000:.2f}} alerts per thousand transactions. A trained model catches more, {{results.test.boosting_cut.recall:.0%}} at
{{results.test.boosting_cut.precision:.0%}} precision, and the gain holds up under resampling. In practice the two fit
together: the rule runs inside the database on every transaction, the model scores the same rows, and both write to
the same alert table an analyst works from."""),

("md", """## References

* Dal Pozzolo, A., Caelen, O., Johnson, R. A. and Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. IEEE Symposium Series on Computational Intelligence. (The dataset's source.)
* Machine Learning Group, Universite Libre de Bruxelles. Credit Card Fraud Detection dataset, Kaggle (mlg-ulb/creditcardfraud).
* Coronel, C. and Morris, S. (2019). Database Systems: Design, Implementation, and Management, 13th edition. Cengage. Chapters 2 to 4 (data models, the relational model, ER modelling) and 7 to 8 (SQL).
* Saito, T. and Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE 10(3), e0118432.
* Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall.
* PCI Security Standards Council. Payment Card Industry Data Security Standard (PCI DSS) v4.0, requirement 3 (protect stored account data)."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
