"""Summarise generation results per setting: abstention rate, number-check alarms, and human accuracy
(if the `human_label` column has been filled with correct / wrong / abstained).

  python scripts/eval_faithfulness.py results/generation_results.csv
"""
import csv, sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/generation_results.csv"
by = defaultdict(list)
with open(path, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        by[r["setting"]].append(r)

print(f"{'setting':<12}{'n':>4}{'abstain%':>10}{'num-alarm%':>12}{'labelled':>10}{'correct%':>10}")
for s, rows in by.items():
    n = len(rows)
    abst = 100 * sum(int(r["abstained"]) for r in rows) / n
    alarm = 100 * sum(1 for r in rows if r["unsupported_numbers"]) / n
    lab = [r for r in rows if r["human_label"].strip()]
    acc = 100 * sum(r["human_label"].strip() == "correct" for r in lab) / len(lab) if lab else float("nan")
    print(f"{s:<12}{n:>4}{abst:>10.1f}{alarm:>12.1f}{len(lab):>10}{acc:>10.1f}")
