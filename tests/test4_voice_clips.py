"""
TEST 4: Layer 1 (AI voice detection) on a folder of labelled clips.

Input : folder of WAV files. The label comes from the file name:
        names starting with "ai_" are AI-generated, names starting with
        "human_" are real. Add the engine after the prefix so results
        are split by engine, e.g. ai_elevenlabs_01.wav, ai_coqui_02.wav,
        human_01.wav.
Usage : /opt/anaconda3/bin/python test4_voice_clips.py voice_clips
Needs : Layer 1 running on port 8000.
"""
import glob
import os
import sys
from collections import defaultdict

from _common import LAYER1_URL, post_file, pct, print_table

folder = sys.argv[1] if len(sys.argv) > 1 else "voice_clips"
rows, by_engine = [], defaultdict(lambda: [0, 0])  # engine -> [correct, total]

for wav in sorted(glob.glob(os.path.join(folder, "*.wav"))):
    name = os.path.basename(wav)
    stem = name[:-4]
    if stem.startswith("ai_"):
        truth, engine = "AI", stem.split("_")[1] if stem.count("_") >= 2 else "unknown"
    elif stem.startswith("human_"):
        truth, engine = "HUMAN", "human"
    else:
        print(f"skip {name}: name must start with ai_ or human_")
        continue
    out = post_file(LAYER1_URL, wav)
    ai_p = float(out["ai_probability"])
    pred = "AI" if ai_p >= 0.5 else "HUMAN"
    ok = pred == truth
    by_engine[engine][1] += 1
    by_engine[engine][0] += int(ok)
    rows.append((name, truth, pct(ai_p), pred, "yes" if ok else "NO"))

print_table(rows, ["file", "truth", "AI%", "predicted", "correct"])

print("\nBy engine (threshold 0.50)")
eng_rows = []
for eng, (c, t) in sorted(by_engine.items()):
    eng_rows.append((eng, f"{c} of {t}", pct(c / t) if t else "-"))
print_table(eng_rows, ["engine", "correct", "accuracy"])
