"""Write reports/card.json, the portfolio card, from results.json. The thumbnail draws test precision and recall of
each method as bars, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("A fraud detection database built in SQL and loaded with {{results.profile.n:,}} real card transactions. On the "
        "last fifth of the data, a rule learned and run in SQL catches {{results.test.sql_rules.recall:.0%}} of fraud "
        "with {{results.test.sql_rules.precision:.0%}} of alerts correct; gradient boosting catches "
        "{{results.test.boosting_cut.recall:.0%}} at {{results.test.boosting_cut.precision:.0%}}. My submitted report's "
        "logistic result came from a 0.5 cut-off ({{results.test.logistic_050.flagged:,}} alerts for "
        "{{results.test.logistic_050.positives}} frauds here). {{results.prose.n_hold}} of {{results.prose.n_claims}} blind claims hold.")


def thumb(res: dict) -> str:
    items = [("SQL rule", res["test"]["sql_rules"]), ("Logistic", res["test"]["logistic_cut"]),
             ("Boosting", res["test"]["boosting_cut"])]
    parts = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
             '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
             'text-anchor="middle">TEST PRECISION vs RECALL</text>',
             '<line x1="20" y1="140" x2="300" y2="140" stroke="#9aa5b1" stroke-width="0.8"/>']
    for i, (name, m) in enumerate(items):
        x0 = 40 + i * 90
        for j, (key, col) in enumerate((("precision", "#1F5C3E"), ("recall", "#B5432F"))):
            h = m[key] * 105
            parts.append(f'<rect x="{x0 + j * 30}" y="{140 - h:.1f}" width="26" height="{h:.1f}" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{x0 + 28}" y="154" font-family="IBM Plex Mono,monospace" font-size="8" '
                     f'fill="rgba(20,30,20,.55)" text-anchor="middle">{name}</text>')
    return "".join(parts) + "</svg>"


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project",
            "title": "Can a Fraud Database Catch Card Fraud with Plain SQL Rules?",
            "desc": render_text(DESC, ctx),
            "stack": ["SQL", "SQLite", "Python", "scikit-learn", "Fraud detection"],
            "page": "projects/ftec-fraud-detection-database-sql.html",
            "thumb": thumb(ctx["results"])}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
