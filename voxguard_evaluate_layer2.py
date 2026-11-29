# Score the Layer 2 scam model on an INDEPENDENT test set.
#
# The CSV must have two columns with a header row:
#     text,label
#     "Please share the OTP sent to your phone",1
#     "Can you pick up some milk on your way home",0
# label: 1 = scam, 0 = normal.
#
# These sentences must be written by OTHER people in their own words, and must never be
# added to the training data or used to design templates. That is what makes the
# score honest.
#
# Run from the VoxGuard folder (next to the two v2 .pkl files):
#   /opt/anaconda3/bin/python voxguard_evaluate_layer2.py independent_test.csv

import sys
import joblib
import pandas as pd

MODEL_PATH = "voxguard_layer2_model_v2.pkl"
VECTORIZER_PATH = "voxguard_layer2_vectorizer_v2.pkl"

if len(sys.argv) < 2:
    sys.exit("Usage: python voxguard_evaluate_layer2.py independent_test.csv")

df = pd.read_csv(sys.argv[1]).dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

df["prob"] = model.predict_proba(vectorizer.transform(df["text"]).toarray())[:, 1]
n_scam, n_normal = int((df.label == 1).sum()), int((df.label == 0).sum())
print(f"Test sentences: {len(df)}  (scam: {n_scam}, normal: {n_normal})\n")

print("If a sentence is flagged when scam probability is at least...")
print(f"{'threshold':>10} {'accuracy':>9} {'missed scams':>14} {'false alarms':>14}")
for t in (0.40, 0.50, 0.70):
    flagged = (df.prob >= t).astype(int)
    fn = int(((flagged == 0) & (df.label == 1)).sum())  # scam we missed
    fp = int(((flagged == 1) & (df.label == 0)).sum())  # normal we flagged
    acc = (flagged == df.label).mean() * 100
    print(f"{t:>10.2f} {acc:>8.1f}% {fn:>7}/{n_scam:<6} {fp:>7}/{n_normal:<6}")

t = 0.50
print(f"\n--- Mistakes at threshold {t:.2f} ---")
missed = df[(df.prob < t) & (df.label == 1)]
alarms = df[(df.prob >= t) & (df.label == 0)]
print(f"\nMISSED SCAMS ({len(missed)}):")
for _, r in missed.iterrows():
    print(f"  {r.prob*100:5.1f}%  {r.text}")
print(f"\nFALSE ALARMS ({len(alarms)}):")
for _, r in alarms.iterrows():
    print(f"  {r.prob*100:5.1f}%  {r.text}")
