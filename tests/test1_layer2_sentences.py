"""
TEST 1: Layer 2 (scam text) on a labelled CSV.

Input : a CSV with columns text,label   (label 1 = scam, 0 = normal)
Usage : /opt/anaconda3/bin/python test1_layer2_sentences.py sentences.csv
Needs : Layer 2 running on port 8001.

Prints every row, then accuracy, missed scams and false alarms at
several thresholds. Saves test1_results.csv next to this script.
"""
import csv
import os
import sys

from _common import LAYER2_URL, post_json, pct, print_table

path = sys.argv[1] if len(sys.argv) > 1 else "sentences.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8")))
print(f"Loaded {len(rows)} sentences from {path}\n")

results = []
for r in rows:
    text = r["text"].strip()
    label = int(r["label"])
    out = post_json(LAYER2_URL, {"text": text})
    results.append({"text": text, "label": label, "prob": out["fraud_probability"],
                    "risk": out["risk_level"]})

# Per-row table
table = [(r["label"], pct(r["prob"]), r["risk"], r["text"][:90]) for r in results]
print_table(table, ["true", "scam%", "band", "text"])

# Summary at thresholds
print("\nSummary by threshold")
summary = []
for th in (0.40, 0.50, 0.60, 0.70):
    tp = sum(1 for r in results if r["label"] == 1 and r["prob"] >= th)
    fn = sum(1 for r in results if r["label"] == 1 and r["prob"] < th)
    fp = sum(1 for r in results if r["label"] == 0 and r["prob"] >= th)
    tn = sum(1 for r in results if r["label"] == 0 and r["prob"] < th)
    total = len(results)
    acc = (tp + tn) / total if total else 0
    summary.append((th, pct(acc), f"{fn} of {tp + fn}", f"{fp} of {tn + fp}"))
print_table(summary, ["threshold", "accuracy", "missed scams", "false alarms"])

out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test1_results.csv")
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["text", "label", "prob", "risk"])
    w.writeheader()
    w.writerows(results)
print(f"\nSaved per-row results to {out_csv}")
