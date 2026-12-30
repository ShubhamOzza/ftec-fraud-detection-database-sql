"""Build the SQLite database from sql/schema.sql and load the ULB transactions, split by time."""
from __future__ import annotations

import hashlib
import sqlite3

import numpy as np
import pandas as pd

from .config import ROOT, load_config

V = [f"V{i}" for i in range(1, 29)]


def connect(cfg: dict) -> sqlite3.Connection:
    return sqlite3.connect(ROOT / cfg["data"]["database"])


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    src = ROOT / cfg["data"]["file"]
    digest = sha256(src)
    if digest != cfg["data"]["sha256"]:
        raise ValueError(f"{src} is not the registered file (sha256 {digest})")
    df = pd.read_csv(src)
    # Stable sort by time keeps the file order within a second; the split is by position in time.
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n = len(df)
    a = int(round(cfg["split"]["train"] * n))
    b = int(round((cfg["split"]["train"] + cfg["split"]["validation"]) * n))
    df["split"] = np.where(df.index < a, "train", np.where(df.index < b, "validation", "test"))
    dbp = ROOT / cfg["data"]["database"]
    dbp.unlink(missing_ok=True)
    con = sqlite3.connect(dbp)
    con.executescript((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
    rows = df[["Time", "Amount", *V, "Class", "split"]].itertuples(index=False, name=None)
    cols = ", ".join(["time_s", "amount", *V, "is_fraud", "split"])
    con.executemany(f"INSERT INTO txn ({cols}) VALUES ({', '.join('?' * (len(V) + 4))})",
                    ((float(r[0]), float(r[1]), *map(float, r[2:30]), int(r[30]), r[31]) for r in rows))
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("card_issuer", "cardholder", "card", "merchant_category", "merchant", "txn", "fraud_rule",
                        "fraud_alert", "app_role", "app_user", "disposition", "compliance_report")}
    con.close()
    return {"sha256": digest, "table_rows": counts}
