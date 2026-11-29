"""Shared helpers for the VoxGuard test scripts. Standard library only."""
import json
import os
import urllib.request
import uuid

LAYER1_URL = "http://localhost:8000/detect-voice"
LAYER2_URL = "http://localhost:8001/detect-fraud"
ORCH_URL = "http://localhost:9000/analyze-chunk"


def post_json(url, payload, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_file(url, wav_path, fields=None, timeout=120):
    """Multipart upload of one file plus optional text fields."""
    boundary = uuid.uuid4().hex
    fields = fields or {}
    body = []
    for k, v in fields.items():
        body.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    with open(wav_path, "rb") as f:
        content = f.read()
    name = os.path.basename(wav_path)
    body.append((f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
                 f"Content-Type: audio/wav\r\n\r\n").encode())
    body.append(content)
    body.append(f"\r\n--{boundary}--\r\n".encode())
    data = b"".join(body)
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def pct(x):
    return f"{100 * float(x):.1f}%"


def print_table(rows, headers):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)))
