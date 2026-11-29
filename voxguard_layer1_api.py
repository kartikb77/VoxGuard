# VoxGuard Layer 1 — FastAPI wrapper around voxguard_xgboost_v3_coqui.pkl
#
# Run:
#   pip install fastapi uvicorn python-multipart librosa parselmouth xgboost joblib --quiet
#   uvicorn voxguard_layer1_api:app --host 0.0.0.0 --port 8000 --reload
#
# Test once running:
#   curl -X POST "http://localhost:8000/detect-voice" -F "file=@fake_sample.mp3"
#
# Contract (matches what your friend's GPT plan assumed for Android):
#   POST /detect-voice
#   Input: multipart/form-data, field "file" = a .wav/.mp3 audio clip
#   Output: {"voice_type": "AI" | "HUMAN", "ai_probability": 0.XX}

import os
import tempfile
import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call
import joblib
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

SR = 16000
MODEL_PATH = "voxguard_xgboost_v3_coqui.pkl"

app = FastAPI(title="VoxGuard Layer 1 - Acoustic Deepfake Detection")

# Allow Android (and anything else) to call this from a different origin.
# Fine to leave wide open for a college demo; would tighten for production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading VoxGuard acoustic model...")
model = joblib.load(MODEL_PATH)
print("Model loaded.")


def rms_normalize(y, target_rms=0.05):
    current_rms = np.sqrt(np.mean(y ** 2))
    if current_rms < 1e-8:
        return y
    return y * (target_rms / current_rms)


def extract_features_v2(file_path):
    try:
        y, sr = librosa.load(file_path, sr=SR)
        y = rms_normalize(y)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)[1:]  # drop MFCC-0
        delta_mfcc = librosa.feature.delta(mfcc)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)

        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        delta_mean = np.mean(delta_mfcc, axis=1)
        delta2_mean = np.mean(delta2_mfcc, axis=1)

        flatness = np.mean(librosa.feature.spectral_flatness(y=y))
        contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))

        sound = parselmouth.Sound(file_path)
        point_process = call(sound, "To PointProcess (periodic, cc)", 75, 600)
        jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        shimmer = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        jitter = 0.0 if np.isnan(jitter) else jitter
        shimmer = 0.0 if np.isnan(shimmer) else shimmer

        return np.hstack([
            mfcc_mean, mfcc_std, delta_mean, delta2_mean,
            flatness, contrast, rolloff, zcr,
            jitter, shimmer
        ])
    except Exception as e:
        print(f"Feature extraction failed: {e}")
        return None


@app.get("/")
def root():
    return {"status": "VoxGuard Layer 1 API running"}


@app.post("/detect-voice")
async def detect_voice(file: UploadFile = File(...)):
    # Save the uploaded chunk to a temp file — librosa/parselmouth need a
    # real file path, not an in-memory stream.
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        features = extract_features_v2(tmp_path)
        if features is None:
            raise HTTPException(status_code=400, detail="Could not process audio file")

        features = features.reshape(1, -1)
        pred = model.predict(features)[0]
        ai_probability = float(model.predict_proba(features)[0][1])

        return {
            "voice_type": "AI" if pred == 1 else "HUMAN",
            "ai_probability": round(ai_probability, 4),
        }
    finally:
        os.remove(tmp_path)  # always clean up the temp file
