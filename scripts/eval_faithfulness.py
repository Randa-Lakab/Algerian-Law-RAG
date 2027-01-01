"""Summarise generation results per setting: abstention rate, number alarms against the gold passage,
and human accuracy (if the `human_label` column has been filled with correct / wrong / abstained).

  python scripts/eval_faithfulness.py results/generation_results.csv
"""
import _common  # noqa: F401
import csv, sys
from collections import defaultdict
from arag.metrics import summarize_generation

path = sys.argv[1] if len(sys.argv) > 1 else "results/generation_results.csv"
by = defaultdict(list)
with open(path, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        by[r["setting"]].append(r)

if any("numbers_not_in_gold" not in r for rows in by.values() for r in rows):
    sys.exit("This CSV is from an older version. Run scripts/run_generation.py again.")

fmt = lambda v: "-" if v is None else f"{v:.1f}"
print(f"{'setting':<12}{'n':>4}{'abstain%':>10}{'gold_n':>8}{'num-alarm%':>12}{'labelled':>10}{'correct%':>10}")
for s, rows in by.items():
    m = summarize_generation(rows)
    print(f"{s:<12}{m['n']:>4}{fmt(m['abstain']):>10}{m['gold_n']:>8}{fmt(m['gold_alarm']):>12}{m['labelled']:>10}{fmt(m['correct']):>10}")
