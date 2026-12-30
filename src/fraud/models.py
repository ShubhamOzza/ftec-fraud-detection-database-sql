"""Logistic regression and gradient boosting on the same time split, with the cut-off chosen on validation."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .db import V


def frame(con: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(f"SELECT txn_id, time_s, amount, {', '.join(V)}, is_fraud, split FROM txn", con)
    df["log_amount"] = np.log1p(df["amount"])
    df["hour"] = (df["time_s"] % 86400) // 3600
    return df


FEATURES = V + ["log_amount", "hour"]


def fit(cfg: dict, df: pd.DataFrame) -> dict:
    tr = df[df.split == "train"]
    lc, bc = cfg["models"]["logistic"], cfg["models"]["boosting"]
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=lc["C"], class_weight=lc["class_weight"],
                                                                max_iter=lc["max_iter"]))
    boost = HistGradientBoostingClassifier(learning_rate=bc["learning_rate"], max_iter=bc["max_iter"],
                                           max_leaf_nodes=bc["max_leaf_nodes"],
                                           l2_regularization=bc["l2_regularization"],
                                           early_stopping=bc["early_stopping"],
                                           validation_fraction=bc["validation_fraction"], random_state=bc["seed"])
    out = {}
    for name, m in (("logistic", logit), ("boosting", boost)):
        m.fit(tr[FEATURES], tr["is_fraud"])
        out[name] = m
    return out


def best_f1_cut(y: np.ndarray, s: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


def evaluate(models: dict, df: pd.DataFrame) -> dict:
    va, te = df[df.split == "validation"], df[df.split == "test"]
    out = {}
    for name, m in models.items():
        sv = m.predict_proba(va[FEATURES])[:, 1]
        st = m.predict_proba(te[FEATURES])[:, 1]
        cut = best_f1_cut(va["is_fraud"].to_numpy(), sv)
        out[name] = {"cut": cut, "val_ap": float(average_precision_score(va["is_fraud"], sv)),
                     "test_ap": float(average_precision_score(te["is_fraud"], st)),
                     "test_scores": st, "test_ids": te["txn_id"].to_numpy()}
        if name == "boosting":
            out[name]["n_iter"] = int(m.n_iter_)
    return out


def confusion(y: np.ndarray, flag: np.ndarray, amount: np.ndarray) -> dict:
    tp = int(np.sum(flag & (y == 1)))
    return {"tp": tp, "flagged": int(flag.sum()), "positives": int(y.sum()), "n": len(y),
            "amount_caught": float(amount[flag & (y == 1)].sum()), "amount_fraud": float(amount[y == 1].sum())}
