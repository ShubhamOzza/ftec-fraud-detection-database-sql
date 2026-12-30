"""Build the database, learn the SQL rules, fit the models, score all of them once on test, write the alerts back
into the database, and save reports/results.json and the figures.

    PYTHONPATH=src python -m fraud.run_all
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import precision_recall_curve

from . import db, figures as F, models as M, rules as R
from .config import ROOT, load_config, load_targets


def profile(con) -> dict:
    q = lambda s, *a: con.execute(s, a).fetchall()  # noqa: E731
    by_split = {s: {"n": n, "fraud": f, "share": f / n, "first_s": a, "last_s": b}
                for s, n, f, a, b in q("SELECT split, COUNT(*), SUM(is_fraud), MIN(time_s), MAX(time_s) FROM txn GROUP BY split")}
    n, f = q("SELECT COUNT(*), SUM(is_fraud) FROM txn")[0]
    amt = {lab: {"median": None, "mean": m, "max": mx} for lab, m, mx in
           q("SELECT is_fraud, AVG(amount), MAX(amount) FROM txn GROUP BY is_fraud")}
    for lab in (0, 1):
        k = q("SELECT COUNT(*) FROM txn WHERE is_fraud = ?", lab)[0][0]
        amt[lab]["median"] = q("SELECT amount FROM txn WHERE is_fraud = ? ORDER BY amount LIMIT 1 OFFSET ?", lab, (k - 1) // 2)[0][0]
    hours = q("SELECT CAST((time_s % 86400) / 3600 AS INT) AS h, COUNT(*), SUM(is_fraud) FROM txn GROUP BY h ORDER BY h")
    return {"n": n, "fraud": f, "share": f / n, "hours_covered": q("SELECT MAX(time_s) FROM txn")[0][0] / 3600,
            "by_split": by_split, "amount": {"legit": amt[0], "fraud": amt[1]},
            "zero_amount": q("SELECT COUNT(*), SUM(is_fraud) FROM txn WHERE amount = 0")[0],
            "duplicates": q(f"SELECT COUNT(*) - COUNT(DISTINCT time_s || '|' || amount || '|' || V1 || '|' || V2) FROM txn")[0][0],
            "by_hour": [{"hour": h, "n": c, "fraud": s, "share": s / c} for h, c, s in hours]}


def main() -> None:
    cfg, tg = load_config(), load_targets()
    built = db.build(cfg)
    con = db.connect(cfg)
    res = {"database": built, "profile": profile(con)}

    # SQL rules
    rc = cfg["rules"]
    qs = np.round(np.arange(0.001, 0.1000001, 0.001), 3)
    th = R.learn_thresholds(con, rc["features"], qs)
    ks = {}
    for k in range(1, len(th) + 1):
        ks[k] = {s: R.metrics(R.counts(con, R.k_of_n(th, k), s)) for s in ("train", "validation")}
    k_best = max(ks, key=lambda k: ks[k]["validation"]["f1"])
    rule_sql = R.k_of_n(th, k_best)
    amt_t = R.quantile(con, "amount", 0.99)
    amount_sql = f"amount > {amt_t!r}"
    con.executemany("INSERT INTO fraud_rule VALUES (?, ?, ?, ?)", [
        ("pca_k_of_n", f"at least {k_best} of {len(th)} components below their train threshold", rule_sql, "train + validation (k)"),
        ("amount_top1pct", "amount above the 99th percentile of training amounts", amount_sql, "train")])
    test = {"flag_nothing": R.metrics(R.counts(con, "0", "test")),
            "amount_rule": R.metrics(R.counts(con, amount_sql, "test")),
            "sql_rules": R.metrics(R.counts(con, rule_sql, "test"))}
    res["rules"] = {"thresholds": th, "k_search": ks, "k": k_best, "sql": rule_sql, "amount_threshold": amt_t}

    # models
    df = M.frame(con)
    fitted = M.fit(cfg, df)
    ev = M.evaluate(fitted, df)
    te = df[df.split == "test"]
    y, amount = te["is_fraud"].to_numpy(), te["amount"].to_numpy()
    curves = {}
    for name, e in ev.items():
        s = e["test_scores"]
        test[f"{name}_cut"] = R.metrics(M.confusion(y, s >= e["cut"], amount)) | {"ap": e["test_ap"]}
        test[f"{name}_050"] = R.metrics(M.confusion(y, s >= 0.5, amount)) | {"ap": e["test_ap"]}
        p, r, _ = precision_recall_curve(y, s)
        curves[name] = (p, r)
        con.executemany("INSERT INTO fraud_alert (txn_id, source, score) VALUES (?, ?, ?)",
                        [(int(i), name, float(v)) for i, v in zip(e["test_ids"], s) if v >= e["cut"]])
    con.execute(f"INSERT INTO fraud_alert (txn_id, source) SELECT txn_id, 'pca_k_of_n' FROM txn WHERE split = 'test' AND {rule_sql}")
    con.execute("""INSERT INTO disposition (alert_id, outcome)
                   SELECT a.alert_id, CASE WHEN t.is_fraud = 1 THEN 'confirmed_fraud' ELSE 'false_positive' END
                   FROM fraud_alert a JOIN txn t USING (txn_id) WHERE a.source = 'boosting'""")
    con.execute("""INSERT INTO compliance_report (period_start, period_end, n_txn, n_alerts, n_confirmed, fraud_amount)
                   SELECT MIN(t.time_s), MAX(t.time_s), COUNT(*),
                          (SELECT COUNT(*) FROM fraud_alert WHERE source = 'boosting'),
                          (SELECT COUNT(*) FROM disposition WHERE outcome = 'confirmed_fraud'),
                          SUM(CASE WHEN t.is_fraud = 1 THEN t.amount ELSE 0 END)
                   FROM txn t WHERE t.split = 'test'""")
    con.commit()
    # Bootstrap over test transactions (added after the first run, not registered): how wide are the test numbers?
    rule_ids = {r[0] for r in con.execute(f"SELECT txn_id FROM txn WHERE split = 'test' AND {rule_sql}")}
    flags = {"sql_rules": np.array([i in rule_ids for i in te["txn_id"]]),
             "logistic_cut": ev["logistic"]["test_scores"] >= ev["logistic"]["cut"],
             "boosting_cut": ev["boosting"]["test_scores"] >= ev["boosting"]["cut"]}
    rng = np.random.default_rng(cfg["models"]["boosting"]["seed"])
    draws = {k: [] for k in flags}
    for _ in range(2000):
        ix = rng.integers(0, len(y), len(y))
        for k, fl in flags.items():
            tp = np.sum(fl[ix] & (y[ix] == 1)); fp = np.sum(fl[ix] & (y[ix] == 0)); fn = np.sum(~fl[ix] & (y[ix] == 1))
            draws[k].append(2 * tp / max(2 * tp + fp + fn, 1))
    d = np.array(draws["boosting_cut"]) - np.array(draws["sql_rules"])
    res["bootstrap"] = {"n": 2000, "f1_ci": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()},
                        "boost_minus_rules_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                        "boost_minus_rules_share_positive": float(np.mean(d > 0))}
    res["database"]["after_scoring"] = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                                        for t in ("fraud_rule", "fraud_alert", "disposition", "compliance_report")}
    res["models"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("test_scores", "test_ids")} for k, v in ev.items()}
    res["test"] = test
    con.close()

    sub = tg["submitted"]
    cl = {
        "c1": test["logistic_050"]["recall"] >= 0.85 and test["logistic_050"]["precision"] <= 0.10,
        "c2": test["boosting_cut"]["precision"] >= 0.80 and test["boosting_cut"]["recall"] >= 0.75,
        "c3": test["sql_rules"]["f1"] >= 0.60,
        "c4": test["boosting_cut"]["f1"] - test["sql_rules"]["f1"] >= 0.10,
        "c5": ev["boosting"]["test_ap"] > ev["logistic"]["test_ap"],
        "c6": test["sql_rules"]["dollar_recall"] >= 0.5,
    }
    res["claims"] = {k: {"text": cfg["claims"][k]["text"], "blind": cfg["claims"][k]["blind"], "holds": bool(v)}
                     for k, v in cl.items()}
    names = {"flag_nothing": "Approve everything", "amount_rule": "SQL: top 1% of amounts",
             "sql_rules": f"SQL: {k_best} of {len(th)} PCA flags", "logistic_050": "Logistic regression, cut-off 0.5",
             "logistic_cut": "Logistic regression, validation cut-off", "boosting_050": "Gradient boosting, cut-off 0.5",
             "boosting_cut": "Gradient boosting, validation cut-off"}
    res["tables"] = {
        "results": {"columns": ["Method", "Precision", "Recall", "F1", "Average precision", "Alerts per 1,000", "Fraud dollars caught"],
                    "rows": [{"Method": names[k], "Precision": f"{v['precision']:.2f}", "Recall": f"{v['recall']:.2f}",
                              "F1": f"{v['f1']:.2f}", "Average precision": f"{v['ap']:.3f}" if "ap" in v else "",
                              "Alerts per 1,000": f"{v['alerts_per_1000']:.2f}", "Fraud dollars caught": f"{v['dollar_recall']:.0%}"}
                             for k, v in ((k, test[k]) for k in names)]},
        "submitted": {"columns": ["Model", "Submitted report (recall / precision)", "This rebuild, test (recall / precision)"],
                      "rows": [{"Model": "Logistic regression", "Submitted report (recall / precision)": f"{sub['logistic_recall']:.0%} / {sub['logistic_precision']:.0%}",
                                "This rebuild, test (recall / precision)": f"{test['logistic_050']['recall']:.0%} / {test['logistic_050']['precision']:.0%} (cut-off 0.5)"},
                               {"Model": "XGBoost (report) / gradient boosting (here)", "Submitted report (recall / precision)": f"{sub['xgboost_recall']:.0%} / {sub['xgboost_precision']:.0%}",
                                "This rebuild, test (recall / precision)": f"{test['boosting_cut']['recall']:.0%} / {test['boosting_cut']['precision']:.0%} (validation cut-off)"}]},
        "tables": {"columns": ["Table", "Rows after the run"], "rows": [
            {"Table": t, "Rows after the run": f"{n:,}"} for t, n in (built["table_rows"] | res["database"]["after_scoring"]).items()]},
        "claims": {"columns": ["Claim", "Statement", "Blind", "Result"], "rows": [
            {"Claim": k, "Statement": v["text"], "Blind": "yes" if v["blind"] else "no",
             "Result": "holds" if v["holds"] else "fails"} for k, v in res["claims"].items()]},
    }
    res["prose"] = {"n_claims": len(cl), "n_hold": sum(cl.values()),
                    "f1_gap_boost_vs_rules": test["boosting_cut"]["f1"] - test["sql_rules"]["f1"]}
    res["figures"] = F.make_all(res, curves)
    (ROOT / "reports" / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps({k: v["holds"] for k, v in res["claims"].items()}))


if __name__ == "__main__":
    main()
