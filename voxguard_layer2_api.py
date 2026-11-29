# VoxGuard Layer 2 — FastAPI wrapper around the sentence-embedding + LogisticRegression scam classifier
#
# Run from the VoxGuard folder (same folder as the two .pkl files):
#   /opt/anaconda3/bin/python -m uvicorn voxguard_layer2_api:app --host 0.0.0.0 --port 8001 --reload
#
# Port 8001 so it can run alongside the Layer 1 API on port 8000.
#
# Test:
#   curl -X POST "http://localhost:8001/detect-fraud" \
#        -H "Content-Type: application/json" \
#        -d '{"text": "Sir your account will be blocked share the OTP immediately"}'
#
# Contract:
#   POST /detect-fraud   body: {"text": "..."}
#   Output: {"fraud_probability": 0.94, "risk_level": "HIGH", "indicators": [...]}

import re
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

CLF_PATH = "voxguard_layer2_clf_v3.pkl"
ENCODER_NAME_PATH = "voxguard_layer2_encoder_name.txt"

# Risk bands. These are starting values: tune them on an INDEPENDENT test set
# (sentences you did not use to build the training templates). Lower the HIGH
# threshold to catch more scams (more false alarms); raise it for fewer false alarms.
MEDIUM_THRESHOLD = 0.50
HIGH_THRESHOLD = 0.70

app = FastAPI(title="VoxGuard Layer 2 - Social Engineering Intent Detection")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

print("Loading VoxGuard Layer 2 model...")
clf = joblib.load(CLF_PATH)
encoder = SentenceTransformer(open(ENCODER_NAME_PATH).read().strip())
print("Layer 2 model loaded.")

# Indicators are simple keyword rules used to EXPLAIN a flagged result in the UI.
# They are NOT what the model used to decide, so describe them that way if asked.
INDICATOR_RULES = {
    "OTP / credential request": r"\botp\b|one.time password|verification code|\bpin\b|\bcvv\b|password|card number",
    "Urgency / pressure": r"immediately|right now|urgent|within \w+ hours?|before midnight|final (notice|warning)|do not hang up|don't hang up",
    "Authority impersonation": r"income tax|cyber crime|police|\brbi\b|enforcement|customs|court|warrant|arrest|legal action|electricity board",
    "Payment / money request": r"transfer|\bpay\b|payment|processing fee|\bfine\b|penalty|rupees|bank details|bank account|\bupi\b",
}


class TextIn(BaseModel):
    text: str


@app.get("/")
def root():
    return {"status": "VoxGuard Layer 2 API running"}


@app.post("/detect-fraud")
def detect_fraud(body: TextIn):
    text = body.text.strip()
    if not text:
        return {"fraud_probability": 0.0, "risk_level": "LOW", "indicators": []}

    vec = np.asarray(encoder.encode([text], normalize_embeddings=True, show_progress_bar=False))
    prob = float(clf.predict_proba(vec)[0][1])

    if prob >= HIGH_THRESHOLD:
        level = "HIGH"
    elif prob >= MEDIUM_THRESHOLD:
        level = "MEDIUM"
    else:
        level = "LOW"

    # Only explain results that were actually flagged.
    indicators = []
    if level != "LOW":
        lowered = text.lower()
        indicators = [name for name, pattern in INDICATOR_RULES.items() if re.search(pattern, lowered)]

    return {
        "fraud_probability": round(prob, 4),
        "risk_level": level,
        "indicators": indicators,
    }
