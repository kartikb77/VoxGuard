# VoxGuard orchestrator: the REAL /analyze-chunk (same JSON as voxguard_mock_server.py).
#
# One chunk in -> Layer 1 (voice) + Whisper (speech to text) -> Layer 2 (scam text on the
# rolling transcript) -> fusion -> one JSON the UI displays.
#
# Needs: Layer 1 API on :8000, Layer 2 API on :8001, ffmpeg installed (brew install ffmpeg)
#   /opt/anaconda3/bin/python -m pip install faster-whisper httpx
# Run (port 9000, replaces the mock):
#   /opt/anaconda3/bin/python -m uvicorn voxguard_orchestrator:app --host 0.0.0.0 --port 9000
#
# Assumes the UI sends NON-overlapping ~5 s chunks (overlap would repeat words in the
# transcript). Each chunk must be a complete audio file (wav/webm/mp4...).

import os, subprocess, tempfile, time
import httpx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel

LAYER1_URL = "http://localhost:8000/detect-voice"
LAYER2_URL = "http://localhost:8001/detect-fraud"
WHISPER_SIZE = os.environ.get("WHISPER_SIZE", "small")  # tiny/base/small. small = better Hinglish, slower
# Words the model should expect on a bank or fraud call; helps spelling of scam vocabulary.
WHISPER_PROMPT = ("Phone call about bank account, OTP, PIN, CVV, KYC, refund, payment, UPI, "
                  "verify, website, link, download, app, Aadhaar, PAN, IFSC.")
ROLLING_CHUNKS = 6      # ~30 s of context for Layer 2
SMOOTH_CHUNKS = 3       # Layer 1 smoothing window
AI_FLAG = 0.8

app = FastAPI(title="VoxGuard orchestrator")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
print(f"Loading Whisper '{WHISPER_SIZE}'...")
whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
print("Ready.")
sessions = {}


def read_wav_float(path: str):
    """Read our 16 kHz mono 16-bit wav into a float32 array. Whisper accepts arrays, so it never
    touches the av library (its version clashes with faster-whisper in some environments)."""
    import wave
    import numpy as np
    with wave.open(path, "rb") as w:
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def to_wav16k(data: bytes) -> str:
    src = tempfile.NamedTemporaryFile(delete=False, suffix=".bin"); src.write(data); src.close()
    out = src.name + ".wav"
    r = subprocess.run(["ffmpeg", "-y", "-i", src.name, "-ar", "16000", "-ac", "1", out],
                       capture_output=True)
    os.unlink(src.name)
    if r.returncode != 0:
        raise ValueError("ffmpeg could not decode this chunk (is it a complete audio file?)")
    return out


def fuse(ai_smoothed, fraud_prob, fraud_level):
    ai_flag = ai_smoothed >= AI_FLAG
    if fraud_level == "HIGH" or (ai_flag and fraud_level == "MEDIUM"):
        level = "HIGH"
    elif fraud_level == "MEDIUM" or ai_flag:
        level = "MEDIUM"
    else:
        level = "LOW"
    reasons = []
    if ai_flag: reasons.append("AI-generated voice detected")
    if fraud_level in ("MEDIUM", "HIGH"): reasons.append("Scam-like language detected")
    label = {"LOW": "SAFE", "MEDIUM": "SUSPICIOUS", "HIGH": "HIGH RISK"}[level]
    message = {
        "LOW": "No risk signals detected so far.",
        "MEDIUM": "Suspicious call. Stay cautious and do not share personal details.",
        "HIGH": "High-risk call. Do not share any OTP, PIN or payment details.",
    }[level]
    return {"level": level, "label": label, "score": round(max(fraud_prob, 0.7 * ai_smoothed), 4),
            "message": message, "reasons": reasons}


@app.get("/health")
def health():
    return {"status": "ok", "mode": "REAL"}


@app.post("/analyze-chunk")
async def analyze_chunk(file: UploadFile = File(...), session_id: str = Form("demo"),
                        chunk_index: int = Form(0)):
    t0 = time.time()
    s = sessions.setdefault(session_id, {"ai": [], "text": []})
    if chunk_index == 0:
        s["ai"].clear(); s["text"].clear()
    wav = to_wav16k(await file.read())
    try:
        segs, _ = whisper.transcribe(read_wav_float(wav), language="en", vad_filter=True,
                                     beam_size=5, initial_prompt=WHISPER_PROMPT)
        chunk_text = " ".join(x.text.strip() for x in segs).strip()
        async with httpx.AsyncClient(timeout=30) as c:
            with open(wav, "rb") as f:
                v = (await c.post(LAYER1_URL, files={"file": ("chunk.wav", f, "audio/wav")})).json()
            s["ai"].append(v["ai_probability"])
            s["text"].append(chunk_text)
            rolling = " ".join(t for t in s["text"][-ROLLING_CHUNKS:] if t)
            if rolling:
                fr = (await c.post(LAYER2_URL, json={"text": rolling})).json()
            else:
                fr = {"fraud_probability": 0.0, "risk_level": "LOW", "indicators": []}
    finally:
        os.unlink(wav)

    win = s["ai"][-SMOOTH_CHUNKS:]
    smoothed = sum(win) / len(win)
    return {
        "session_id": session_id, "chunk_index": chunk_index,
        "voice": {"voice_type": v["voice_type"], "ai_probability": round(v["ai_probability"], 4),
                  "smoothed_ai_probability": round(smoothed, 4)},
        "transcript": {"chunk_text": chunk_text, "rolling_text": rolling},
        "fraud": fr,
        "final": fuse(smoothed, fr["fraud_probability"], fr["risk_level"]),
        "latency_ms": int((time.time() - t0) * 1000),
    }
