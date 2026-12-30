import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fraud import rules as R
from fraud.models import best_f1_cut, confusion

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.executescript((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
    rows = [(i, 0.0, a, v, f, "train") for i, (a, v, f) in enumerate(
        [(10, -9, 1), (20, -8, 1), (30, -1, 0), (40, 0, 0), (50, 1, 0), (60, -7, 0)])]
    c.executemany("INSERT INTO txn (txn_id, time_s, amount, V14, is_fraud, split) VALUES (?, ?, ?, ?, ?, ?)", rows)
    return c


def test_counts_and_metrics(con):
    m = R.metrics(R.counts(con, "V14 < -5", "train"))
    assert (m["tp"], m["flagged"], m["positives"]) == (2, 3, 2)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == 1.0
    assert m["dollar_recall"] == 1.0


def test_quantile_is_order_statistic(con):
    assert R.quantile(con, "amount", 0.0) == 10
    assert R.quantile(con, "amount", 1.0) == 60


def test_k_of_n_sql():
    sql = R.k_of_n({"V1": {"threshold": -1.0}, "V2": {"threshold": -2.0}}, 2)
    assert sql == "((V1 < -1.0) + (V2 < -2.0)) >= 2"


def test_schema_enforces_labels(con):
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO txn (time_s, amount, is_fraud, split) VALUES (0, 1, 2, 'train')")
    assert con.execute("SELECT COUNT(*) FROM app_role").fetchone()[0] == 3


def test_best_f1_cut_and_confusion():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    assert best_f1_cut(y, s) == pytest.approx(0.35)
    c = confusion(y, s >= 0.5, np.array([1.0, 2.0, 3.0, 4.0]))
    assert (c["tp"], c["flagged"], c["amount_caught"], c["amount_fraud"]) == (1, 1, 4.0, 7.0)


@pytest.mark.skipif(not (ROOT / "reports" / "results.json").exists(), reason="run_all not run yet")
def test_documents_are_current():
    for tool in ("render.py", "make_notebook.py"):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / tool), "--check"], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
