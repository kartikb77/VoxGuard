"""
TEST 3: Speed of each service on this laptop.

Input : one WAV clip (about 5 seconds) and a sentence to score.
Usage : /opt/anaconda3/bin/python test3_latency.py clip.wav
Needs : Layers 1 and 2 and the orchestrator running.
Runs each call 10 times and prints average and worst time.
"""
import statistics
import sys
import time

from _common import LAYER1_URL, LAYER2_URL, ORCH_URL, post_file, post_json

wav = sys.argv[1] if len(sys.argv) > 1 else "clip.wav"
sentence = "Your bank account will be blocked. Share the OTP now to verify your identity."
N = 10


def timed(fn):
    times = []
    for _ in range(N):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.mean(times), max(times)


def l1():
    post_file(LAYER1_URL, wav)


def l2():
    post_json(LAYER2_URL, {"text": sentence})


def full():
    post_file(ORCH_URL, wav, {"session_id": "latency", "chunk_index": 0})


for name, fn in [("Layer 2 (text only)", l2), ("Layer 1 (voice only)", l1),
                 ("Full pipeline (orchestrator)", full)]:
    fn()  # warm-up call, not timed
    avg, worst = timed(fn)
    print(f"{name:30s} average {avg:8.1f} ms   worst {worst:8.1f} ms   ({N} runs)")
