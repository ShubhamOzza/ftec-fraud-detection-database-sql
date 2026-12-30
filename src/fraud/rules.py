"""SQL rules: thresholds learned with queries on the training rows, then run as WHERE clauses."""
from __future__ import annotations

import sqlite3

import numpy as np


def quantile(con: sqlite3.Connection, col: str, q: float, split: str = "train") -> float:
    n = con.execute("SELECT COUNT(*) FROM txn WHERE split = ?", (split,)).fetchone()[0]
    k = int(np.floor(q * (n - 1)))
    return con.execute(f"SELECT {col} FROM txn WHERE split = ? ORDER BY {col} LIMIT 1 OFFSET ?",
                       (split, k)).fetchone()[0]


def counts(con: sqlite3.Connection, condition: str, split: str) -> dict:
    """Confusion counts and fraud dollars for one WHERE condition on one split, computed in SQL."""
    tp, flagged, pos, amt_caught, amt_all = con.execute(
        f"""SELECT SUM(CASE WHEN ({condition}) AND is_fraud = 1 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN ({condition}) THEN 1 ELSE 0 END),
                   SUM(is_fraud),
                   SUM(CASE WHEN ({condition}) AND is_fraud = 1 THEN amount ELSE 0 END),
                   SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END)
            FROM txn WHERE split = ?""", (split,)).fetchone()
    n = con.execute("SELECT COUNT(*) FROM txn WHERE split = ?", (split,)).fetchone()[0]
    return {"tp": tp or 0, "flagged": flagged or 0, "positives": pos, "n": n,
            "amount_caught": amt_caught or 0.0, "amount_fraud": amt_all}


def metrics(c: dict) -> dict:
    p = c["tp"] / c["flagged"] if c["flagged"] else 0.0
    r = c["tp"] / c["positives"] if c["positives"] else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "alerts_per_1000": 1000 * c["flagged"] / c["n"],
            "dollar_recall": c["amount_caught"] / c["amount_fraud"] if c["amount_fraud"] else 0.0,
            "tp": c["tp"], "flagged": c["flagged"], "positives": c["positives"], "n": c["n"]}


def learn_thresholds(con: sqlite3.Connection, features: list[str], qs: np.ndarray) -> dict:
    """For each feature, the lower-tail train quantile whose rule "feature < t" has the best F1 on train."""
    out = {}
    for f in features:
        best = None
        for q in qs:
            t = quantile(con, f, float(q))
            m = metrics(counts(con, f"{f} < {t!r}", "train"))
            if best is None or m["f1"] > best["f1"]:
                best = {"q": float(q), "threshold": float(t), **m}
        out[f] = best
    return out


def k_of_n(thresholds: dict, k: int) -> str:
    flags = " + ".join(f"({f} < {v['threshold']!r})" for f, v in thresholds.items())
    return f"({flags}) >= {k}"
