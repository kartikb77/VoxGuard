# VoxGuard

VoxGuard is a dual-layer detection system for phone calls. It checks each 5-second chunk of audio for two things:

1. **Layer 1 (voice):** whether the voice is likely AI-generated, using XGBoost on 60 acoustic features.
2. **Layer 2 (text):** whether the transcribed speech contains scam or social-engineering language, using a MiniLM sentence encoder with logistic regression.

An orchestrator combines both results into a risk level for the dashboard. An AI voice alone never produces HIGH RISK; scam language is also required.

B.Tech Major Project, Yeshwantrao Chavan College of Engineering (YCCE), Nagpur, Department of Computer Science and Design.

## Architecture

```
Browser (dashboard, port 5500)
        │  uploads 5-second audio chunk
        ▼
Orchestrator (port 9000)
  ├─ ffmpeg: convert to 16 kHz mono WAV
  ├─ faster-whisper: transcribe speech
  ├─ Layer 1 API (port 8000): voice score  ──► XGBoost on 60 features
  └─ Layer 2 API (port 8001): text score   ──► MiniLM + logistic regression
        │
        ▼
Risk level, label, score and reasons → dashboard
```

## Repository contents

| File | Purpose |
|---|---|
| `voxguard_ui.html` | Dashboard page: records audio and shows the verdict |
| `voxguard_orchestrator.py` | Entry point; converts, transcribes, calls both layers, combines results |
| `voxguard_layer1_api.py` | Layer 1 service (voice detection) |
| `voxguard_layer2_api.py` | Layer 2 service (text detection, MiniLM) |
| `voxguard_xgboost_v3_coqui.pkl` | Trained XGBoost model for Layer 1 |
| `voxguard_layer2_clf_v3.pkl` | Trained logistic regression for Layer 2 |
| `voxguard_layer2_encoder_name.txt` | Name of the sentence-encoder model used by Layer 2 |
| `tests/` | Test scripts for Layer 2 sentences, latency, and voice clips |
| `layer2_baseline/` | Earlier Layer 2 versions kept for comparison |
| `*.ipynb` | Training notebooks |

## Requirements

- macOS or Linux
- Python 3.10 or newer (the commands below use Anaconda's Python; any Python environment with the packages installed will work)
- `ffmpeg`
- Internet access the first time Layer 2 starts, to download the MiniLM encoder

Install ffmpeg:
```bash
brew install ffmpeg
```

Install Python packages:
```bash
pip install fastapi uvicorn httpx joblib numpy scikit-learn xgboost librosa praat-parselmouth sentence-transformers faster-whisper python-multipart
```

## Running locally

Run each command in its own terminal, in this order. Wait for "Application startup complete" before starting the next.

**1. Layer 1 (port 8000)**
```bash
cd VoxGuard
python -m uvicorn voxguard_layer1_api:app --host 0.0.0.0 --port 8000
```

**2. Layer 2 (port 8001)**
```bash
cd VoxGuard
python -m uvicorn voxguard_layer2_api:app --host 0.0.0.0 --port 8001
```

**3. Orchestrator (port 9000)**
```bash
cd VoxGuard
python -m uvicorn voxguard_orchestrator:app --host 0.0.0.0 --port 9000
```

**4. Dashboard (port 5500)**
```bash
cd VoxGuard
python3 -m http.server 5500
```

Then open:
```
http://localhost:5500/voxguard_ui.html
```

Check that the APIs respond:
```bash
curl http://localhost:8000/
curl http://localhost:8001/
```

To stop everything:
```bash
for p in 8000 8001 9000 5500; do lsof -t -i :$p | xargs kill -9 2>/dev/null; done
```

## Results

| Measure | Result |
|---|---|
| Layer 1, 5-fold cross-validation | 93.87% ± 1.16% |
| Layer 1, held-out test (n = 428) | 93.46% |
| Layer 1 latency, average per chunk | 51.8 ms |
| Layer 2 latency, average per request | 9.9 ms |
| Full pipeline, average per clip (10 runs, one clip) | 1950.6 ms |

Results are measured on the project's own test data and should not be read as real-world accuracy.

## Limitations

- Trained on a limited set of real and synthetic clips; accuracy on other speech-synthesis systems, phone codecs or noisy environments is not established.
- The full pipeline is not real-time: most of the delay comes from ffmpeg and Whisper transcription.
- The dashboard only works while the services are running locally, or while they are exposed through a tunnel. No permanent hosting is configured.

## Team

- Kartik Borekar
- Masudur Rahaman Laskar
- Shivam Jawarkar
- Parth Mahakalkar
- Sanket Kapkar

**Guide:** Prof. Manish Hadap
**Co-guide:** Prof. Pooja Pande

## License

Academic project. Add a license here if you plan to make the code reusable.
