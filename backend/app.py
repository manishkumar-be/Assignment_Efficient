"""
Animal classifier web app: serves the page at "/" and the model at "/predict".

Files needed next to this one (backend/): model.tflite, class_names.json
Optional: novelty.npz (unknown check). The page is ../frontend/index.html; it is served
at "/" when present, and can also be hosted on its own (e.g. Vercel).

Every prediction gets one of three answers:
    looks unlike all training photos (novelty.npz) -> "Unknown class: Unfamiliar object."
    confidence <  UNKNOWN_BELOW                    -> "Unknown class: Unfamiliar object."
    confidence >= KNOWN_MIN_CONFIDENCE             -> "Known class: Dog (94% confidence)."
    anything in between                            -> "Uncertain prediction: Needs human review."
novelty.npz (from build_novelty.py) is optional but strongly recommended: a closed-set
model is often very confident on things it has never seen. Confidence thresholds can be
changed with environment variables, without retraining.

Run locally (inside backend/):  uvicorn app:app --reload   then open http://127.0.0.1:8000
"""
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

HERE = Path(__file__).parent
KNOWN_MIN = float(os.environ.get("KNOWN_MIN_CONFIDENCE", "0.80"))
UNKNOWN_BELOW = float(os.environ.get("UNKNOWN_BELOW", "0.50"))
MAX_BYTES = 10 * 1024 * 1024

CLASSES = json.loads((HERE / "class_names.json").read_text())
interp = Interpreter(model_path=str(HERE / "model.tflite"), num_threads=1)
interp.allocate_tensors()
_inp = interp.get_input_details()[0]
_outs = interp.get_output_details()
_prob = next((o for o in _outs if int(o["shape"][-1]) == len(CLASSES)), None)
if _prob is None:
    raise RuntimeError("class_names.json does not match the model's number of outputs")
_feat = next((o for o in _outs if o is not _prob), None)
SIZE = int(_inp["shape"][1])                 # 260 for EfficientNet-B2
lock = threading.Lock()

NOVELTY = None
if (HERE / "novelty.npz").exists() and _feat is not None:
    _z = np.load(HERE / "novelty.npz")
    NOVELTY = {"bank": _z["bank"].astype(np.float32), "threshold": float(_z["threshold"]),
               "k": int(_z["k"])}

app = FastAPI(title="Animal classifier")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def prepare(data: bytes) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    # same as keras image_dataset_from_directory(image_size=(260, 260)): plain resize
    img = img.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None]   # 0-255; the model rescales itself


def novelty(feat: np.ndarray):
    if NOVELTY is None:
        return None
    f = feat / (np.linalg.norm(feat) + 1e-12)
    sims = NOVELTY["bank"] @ f
    k = NOVELTY["k"]
    return float(1.0 + np.partition(-sims, k - 1)[k - 1])


def classify(x: np.ndarray) -> dict:
    with lock:
        interp.set_tensor(_inp["index"], x)
        interp.invoke()
        probs = interp.get_tensor(_prob["index"])[0].astype(float)
        feat = interp.get_tensor(_feat["index"])[0].astype(np.float32) if _feat else None
    order = np.argsort(probs)[::-1]
    best, conf = CLASSES[order[0]], float(probs[order[0]])
    nov = novelty(feat) if feat is not None else None
    if (nov is not None and nov > NOVELTY["threshold"]) or conf < UNKNOWN_BELOW:
        status, msg = "unknown", "Unknown class: Unfamiliar object."
    elif conf >= KNOWN_MIN:
        status, msg = "known", f"Known class: {best.capitalize()} ({conf:.0%} confidence)."
    else:
        status, msg = "uncertain", "Uncertain prediction: Needs human review."
    return {
        "status": status,
        "message": msg,
        "label": best if status != "unknown" else None,
        "confidence": conf,
        "novelty": nov,
        "top3": [{"label": CLASSES[i], "probability": float(probs[i])} for i in order[:3]],
    }


PAGE = next((p for p in [HERE.parent / "frontend" / "index.html", HERE / "index.html"]
             if p.exists()), None)


@app.get("/")
def page():
    if PAGE is None:
        return {"status": "ok", "message": "API is running. POST an image to /predict."}
    return FileResponse(PAGE)


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES, "input_size": SIZE,
            "known_min_confidence": KNOWN_MIN, "unknown_below": UNKNOWN_BELOW,
            "novelty_check": NOVELTY is not None,
            "novelty_threshold": NOVELTY["threshold"] if NOVELTY else None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB")
    try:
        x = prepare(data)
    except Exception:
        raise HTTPException(400, "Could not read that file as an image")
    return classify(x)
