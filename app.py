"""Web server for the handwritten maths solver.

    python app.py                 # development, http://127.0.0.1:5000
    python app.py --serve         # production server (waitress), 0.0.0.0:8000
    gunicorn -w 2 -b 0.0.0.0:8000 app:app

Endpoints
    GET  /           the drawing page
    GET  /health     liveness and readiness, including whether the model loaded
    POST /solve      {image, method?, grammar?} -> reading, answer, status, warnings
    POST /resolve    {symbols, corrections} -> re-read after the user fixes a symbol,
                     without running the vision model again
    POST /feedback   {image, label} -> save a corrected symbol for later retraining
                     (opt-in; the page only sends this when the box is ticked)

Hardening (P0-7): request size cap, pixel cap, a simple per-IP rate limit, no
debug mode, and no filesystem paths taken from the request.
"""
import argparse
import base64
import os
import threading
import time
from collections import deque

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from mathsolver.config import MAX_PIXELS, MAX_UPLOAD_MB, RATE_LIMIT_PER_MIN
from mathsolver.dataset import SAFE
from mathsolver.pipeline import get_classifier, interpret, recognise, resolve
from mathsolver.symbols import CLASSES, MATH_CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))
COLLECTED = os.path.join(HERE, "data", "collected")
START = time.time()

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = int(MAX_UPLOAD_MB * 1024 * 1024)
app.config["JSON_SORT_KEYS"] = False

_hits = {}
_lock = threading.Lock()


def rate_limited(ip):
    """Crude per-process, per-IP limit. Put a real limiter in the reverse proxy."""
    if RATE_LIMIT_PER_MIN <= 0:
        return False
    now = time.time()
    with _lock:
        q = _hits.setdefault(ip, deque())
        while q and now - q[0] > 60:
            q.popleft()
        if len(_hits) > 4096:                       # keep the table from growing forever
            for k in [k for k, v in _hits.items() if not v]:
                _hits.pop(k, None)
        if len(q) >= RATE_LIMIT_PER_MIN:
            return True
        q.append(now)
        return False


def decode_image(payload, key="image"):
    """base64 data URL -> grayscale ndarray. Raises ValueError with a clear message."""
    raw = base64.b64decode(str(payload[key]).split(",")[-1], validate=False)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise ValueError("Could not read the image. Try drawing again or upload a PNG or JPG.")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        scale = (MAX_PIXELS / (img.shape[0] * img.shape[1])) ** 0.5
        img = cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    return img


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/health")
def health():
    """Liveness plus whether the model is actually loadable."""
    ok, detail = True, "model loaded"
    try:
        clf = get_classifier()
        _ = clf.model
    except Exception as e:                            # noqa: BLE001 - report, never crash
        ok, detail = False, f"{type(e).__name__}: {e}"
    body = {"status": "ok" if ok else "degraded", "model": detail,
            "uptime_seconds": round(time.time() - START, 1),
            "classes": len(CLASSES), "version": "2.0"}
    if ok:
        body["calibration_temperature"] = get_classifier().temperature
    return jsonify(body), (200 if ok else 503)


@app.errorhandler(413)
def too_large(_e):
    return jsonify(error=f"That image is larger than {MAX_UPLOAD_MB:g} MB."), 413


@app.post("/solve")
def solve():
    if rate_limited(request.remote_addr or "?"):
        return jsonify(error="Too many requests, please wait a moment."), 429
    d = request.get_json(silent=True) or {}
    if "image" not in d:
        return jsonify(error="No image was sent."), 400
    try:
        img = decode_image(d)
    except (ValueError, TypeError, base64.binascii.Error):
        return jsonify(error="Could not read the image. Try drawing again or upload a PNG or JPG."), 400
    method = d.get("method", "auto")
    if method not in ("auto", "otsu", "adaptive"):
        method = "auto"
    symbols, info, warnings = recognise(img, method, get_classifier())
    res = interpret(symbols, info, warnings, grammar=bool(d.get("grammar", True)))
    return jsonify(res)


@app.post("/resolve")
def resolve_route():
    """Re-read after the user corrects one symbol -- no vision, so it is instant."""
    if rate_limited(request.remote_addr or "?"):
        return jsonify(error="Too many requests, please wait a moment."), 429
    d = request.get_json(silent=True) or {}
    tops = d.get("symbols")
    if not isinstance(tops, list) or not tops:
        return jsonify(error="Send the 'symbols' list from the last /solve response."), 400
    if len(tops) > 64:
        return jsonify(error="Too many symbols."), 400
    corrections = {}
    for k, v in (d.get("corrections") or {}).items():
        try:
            i = int(k)
        except (TypeError, ValueError):
            return jsonify(error="Corrections must be keyed by symbol number."), 400
        if v not in MATH_CLASSES:
            return jsonify(error=f"'{v}' is not a symbol this solver knows."), 400
        if not 0 <= i < len(tops):
            return jsonify(error="Correction refers to a symbol that does not exist."), 400
        corrections[i] = v
    cleaned = []
    for t in tops:
        if not isinstance(t, list):
            return jsonify(error="Malformed symbols list."), 400
        cleaned.append([(str(c), float(p)) for c, p in t[:8]])
    return jsonify(resolve(cleaned, corrections, grammar=bool(d.get("grammar", True))))


@app.post("/feedback")
def feedback():
    """Opt-in: keep a corrected symbol crop for later retraining (P0-1)."""
    if rate_limited(request.remote_addr or "?"):
        return jsonify(error="Too many requests, please wait a moment."), 429
    d = request.get_json(silent=True) or {}
    label = d.get("label")
    if label not in CLASSES:
        return jsonify(error="Unknown label."), 400
    try:
        img = decode_image(d)
    except (ValueError, TypeError, base64.binascii.Error):
        return jsonify(error="Could not read the image."), 400
    folder = os.path.join(COLLECTED, SAFE[label])     # label is validated against CLASSES
    os.makedirs(folder, exist_ok=True)
    name = f"{int(time.time() * 1000)}_{np.random.randint(1e6):06d}.png"
    cv2.imwrite(os.path.join(folder, name), img)
    n = sum(len(files) for _, _, files in os.walk(COLLECTED))
    return jsonify(saved=True, label=label, stored=f"data/collected/{SAFE[label]}/{name}",
                   total_collected=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="run the production server (waitress)")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    try:
        _ = get_classifier().model
        print("model loaded")
    except Exception as e:                            # noqa: BLE001
        print(f"WARNING: {e}\nThe page will load but /solve will fail until you run train.py.")
    if a.serve:
        from waitress import serve as waitress_serve
        host, port = a.host or "0.0.0.0", a.port or 8000
        print(f"serving on http://{host}:{port}")
        waitress_serve(app, host=host, port=port, threads=4)
    else:
        app.run(host=a.host or "127.0.0.1", port=a.port or 5000, debug=False)


if __name__ == "__main__":
    main()
