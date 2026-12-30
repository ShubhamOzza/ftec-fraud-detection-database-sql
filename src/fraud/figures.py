"""Figures for the fraud project, written to figures/ and docs/figures/."""
from __future__ import annotations

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import vizstyle as V  # noqa: E402
from .config import ROOT  # noqa: E402


def _save(fig, name):
    p = ROOT / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy(p, ROOT / "docs" / "figures" / name)
    return f"figures/{name}"


def by_hour(res):
    h = res["profile"]["by_hour"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4))
    ax[0].bar([x["hour"] for x in h], [x["n"] / 1000 for x in h], color=V.SERIES[0], width=0.8)
    ax[0].set_title("Transactions by hour of day")
    ax[0].set_ylabel("thousands")
    ax[1].bar([x["hour"] for x in h], [100 * x["share"] for x in h], color=V.SERIES[1], width=0.8)
    ax[1].set_title("Share that is fraud, by hour")
    ax[1].set_ylabel("%")
    for a in ax:
        a.set_xlabel("hour (time since the first transaction, mod 24 h)")
    return _save(fig, "fig1_by_hour.png")


def pr(res, curves):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, (name, lab) in enumerate((("logistic", "logistic regression"), ("boosting", "gradient boosting"))):
        p, r = curves[name]
        ax.plot(r, p, color=V.SERIES[i], label=f"{lab} (AP {res['models'][name]['test_ap']:.2f})")
        m = res["test"][f"{name}_cut"]
        ax.plot(m["recall"], m["precision"], "o", ms=8, color=V.SERIES[i], mec="white", mew=1.5)
    for key, lab, mk in (("sql_rules", "SQL PCA rule", "s"), ("amount_rule", "SQL amount rule", "D")):
        m = res["test"][key]
        ax.plot(m["recall"], m["precision"], mk, ms=8, color=V.SERIES[2] if key == "sql_rules" else V.NEUTRAL,
                mec="white", mew=1.5, label=lab)
    ax.set_xlabel("recall (share of test fraud flagged)")
    ax.set_ylabel("precision (share of alerts that are fraud)")
    ax.set_title("Test set: precision against recall (dots: the chosen cut-offs)")
    ax.legend(loc="lower left")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    return _save(fig, "fig2_precision_recall.png")


def make_all(res, curves):
    V.apply()
    return {"by_hour": by_hour(res), "pr": pr(res, curves)}
