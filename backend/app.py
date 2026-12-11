"""
Animal classifier web app: serves the page at "/" and the model at "/predict".

Files in backend/:
    model.tflite       required  EfficientNet-B2 (outputs: class probabilities + pooled features)
    class_names.json   required  the class names, in training order (10 animals, or
                                 10 animals + "unfamiliar" for an 11-class model)
    novelty.npz        expected  reference features for the unfamiliar-image check
The page is ../frontend/index.html, served at "/" (it can also be hosted on its own).

Decision order for every image:
    1. run the TFLite model -> class probabilities + image features
    2. novelty check (novelty.npz): too far from all training photos  -> "unknown"
    2b. 11-class model: top class is "unfamiliar" (UNFAMILIAR_CLASS)   -> "unknown"
    3. confidence <  UNKNOWN_BELOW        (default 0.30)               -> "unknown"
    4. confidence >= KNOWN_MIN_CONFIDENCE (default 0.80)               -> "known"
    5. otherwise                                                       -> "uncertain"
Softmax confidence alone is never treated as proof: if novelty.npz is missing or
incompatible, a would-be "known" result is downgraded to "uncertain" (human review).

Run locally (repo root):  uvicorn app:app --app-dir backend --reload
"""
import io
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

log = logging.getLogger("animal-classifier")
HERE = Path(__file__).parent
MAX_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 50_000_000            # refuse decompression bombs


def _threshold(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        raise RuntimeError(f"{name} must be a number between 0 and 1")
    if not 0.0 <= v <= 1.0:
        raise RuntimeError(f"{name} must be between 0 and 1, got {v}")
    return v


UNFAMILIAR_CLASS = os.environ.get("UNFAMILIAR_CLASS", "unfamiliar").strip().lower()
KNOWN_MIN = _threshold("KNOWN_MIN_CONFIDENCE", 0.80)
UNKNOWN_BELOW = _threshold("UNKNOWN_BELOW", 0.30)
if UNKNOWN_BELOW > KNOWN_MIN:
    raise RuntimeError("UNKNOWN_BELOW must not be larger than KNOWN_MIN_CONFIDENCE")

MESSAGES = {
    "known": "Animal successfully identified.",
    "uncertain": "Human verification is recommended.",
    "unknown": "Unfamiliar object detected.",
}


class Model:
    """Everything loaded once at startup. `errors` explains anything that is missing."""

    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.interp = None
        self.classes: list[str] = []
        self.size = 260
        self.novelty = None
        self.unfamiliar_idx = None
        self.animal_idx: list[int] = []
        self.lock = threading.Lock()

    def load(self):
        model_path, names_path = HERE / "model.tflite", HERE / "class_names.json"
        if not names_path.exists():
            self.errors.append("class_names.json is missing from backend/")
        else:
            try:
                self.classes = [str(c) for c in json.loads(names_path.read_text())]
                self.unfamiliar_idx = next((i for i, c in enumerate(self.classes)
                                            if c.lower() == UNFAMILIAR_CLASS), None)
                self.animal_idx = [i for i in range(len(self.classes)) if i != self.unfamiliar_idx]
            except Exception as e:
                self.errors.append(f"class_names.json could not be read: {e}")
        if not model_path.exists():
            self.errors.append("model.tflite is missing from backend/")
        else:
            try:
                from ai_edge_litert.interpreter import Interpreter
                self.interp = Interpreter(model_path=str(model_path), num_threads=1)
                self.interp.allocate_tensors()
            except Exception as e:
                self.errors.append(f"model.tflite could not be loaded: {e}")
                self.interp = None
        if self.interp is None or not self.classes:
            return

        self.inp = self.interp.get_input_details()[0]
        self.size = int(self.inp["shape"][1])
        outs = self.interp.get_output_details()
        self.prob = next((o for o in outs if int(o["shape"][-1]) == len(self.classes)), None)
        if self.prob is None:
            self.errors.append(f"class_names.json lists {len(self.classes)} classes but the "
                               "model has no output of that size")
            return
        self.feat = next((o for o in outs if o is not self.prob), None)

        nov_path = HERE / "novelty.npz"
        if not nov_path.exists():
            self.warnings.append("novelty.npz is missing: unfamiliar images cannot be detected "
                                 "reliably, so no result will be marked 'known'")
        elif self.feat is None:
            self.warnings.append("model.tflite has no feature output (re-run convert_to_tflite.py): "
                                 "novelty check disabled")
        else:
            try:
                z = np.load(nov_path)
                bank = z["bank"].astype(np.float32)
                dim = int(self.feat["shape"][-1])
                if bank.ndim != 2 or bank.shape[1] != dim:
                    raise ValueError(f"novelty.npz has {bank.shape[-1]}-number features but the "
                                     f"model gives {dim}; rebuild it with build_novelty.py")
                self.novelty = {"bank": bank, "threshold": float(z["threshold"]),
                                "k": min(int(z["k"]), len(bank))}
            except Exception as e:
                self.warnings.append(f"novelty.npz could not be used: {e}")

    @property
    def ready(self):
        return not self.errors

    def run(self, x: np.ndarray):
        with self.lock:
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            probs = self.interp.get_tensor(self.prob["index"])[0].astype(np.float64)
            feat = (self.interp.get_tensor(self.feat["index"])[0].astype(np.float32)
                    if self.feat is not None else None)
        return probs, feat

    def novelty_score(self, feat):
        """Cosine distance to the k-th nearest training photo (higher = less familiar)."""
        if self.novelty is None or feat is None:
            return None
        f = feat / (np.linalg.norm(feat) + 1e-12)
        sims = self.novelty["bank"] @ f
        k = self.novelty["k"]
        return float(1.0 + np.partition(-sims, k - 1)[k - 1])


M = Model()


@asynccontextmanager
async def lifespan(_app):
    M.load()                                   # once, at startup
    for e in M.errors:
        log.error(e)
    for w in M.warnings:
        log.warning(w)
    yield


app = FastAPI(title="Animal classifier", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def prepare(data: bytes, size: int) -> np.ndarray:
    """Same as Keras image_dataset_from_directory(image_size=(260, 260)): plain resize, 0-255."""
    with Image.open(io.BytesIO(data)) as img:
        img.load()                             # forces a full decode: catches truncated files
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None]


def decide(probs: np.ndarray, novelty) -> dict:
    top = int(np.argmax(probs))
    # animal classes only: "unfamiliar" is never shown as an animal or in the top 3
    animals = sorted(M.animal_idx, key=lambda i: probs[i], reverse=True)
    best = animals[0]
    conf = float(probs[top]) if top == M.unfamiliar_idx else float(probs[best])
    label = M.classes[best]
    top3 = [{"label": M.classes[i], "probability": round(float(probs[i]), 4)} for i in animals[:3]]

    if novelty is not None and novelty > M.novelty["threshold"]:
        status, reason = "unknown", "novelty"
    elif top == M.unfamiliar_idx:
        status, reason = "unknown", "unfamiliar_class"
    elif conf < UNKNOWN_BELOW:
        status, reason = "unknown", "low_confidence"
    elif conf >= KNOWN_MIN and novelty is not None:
        status, reason = "known", "confident"
    elif conf >= KNOWN_MIN:                    # confident, but no novelty check available
        status, reason = "uncertain", "no_novelty_check"
    else:
        status, reason = "uncertain", "medium_confidence"

    return {
        "status": status,
        "message": MESSAGES[status],
        "label": None if status == "unknown" else label,
        "confidence": round(conf, 4),
        "top3": [] if status == "unknown" else top3,
        "reason": reason,
        "novelty": None if novelty is None else round(novelty, 4),
    }


@app.get("/")
def page():
    for p in (HERE.parent / "frontend" / "index.html", HERE / "index.html"):
        if p.exists():
            return FileResponse(p)
    return {"status": "ok", "message": "API is running. POST an image to /predict."}


@app.get("/health")
def health():
    return {
        "status": "ok" if M.ready else "error",
        "errors": M.errors,
        "warnings": M.warnings,
        "classes": M.classes,
        "unfamiliar_class": M.classes[M.unfamiliar_idx] if M.unfamiliar_idx is not None else None,
        "input_size": M.size,
        "known_min_confidence": KNOWN_MIN,
        "unknown_below": UNKNOWN_BELOW,
        "novelty_check": M.novelty is not None,
        "novelty_threshold": M.novelty["threshold"] if M.novelty else None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not M.ready:
        raise HTTPException(503, "Model not available: " + "; ".join(M.errors))
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB.")
    try:
        x = prepare(data, M.size)
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(400, "Unsupported or invalid image. Please upload a JPG, PNG or WebP photo.")
    except Exception:
        raise HTTPException(400, "The image appears to be corrupted and could not be read.")
    probs, feat = M.run(x)
    if not np.all(np.isfinite(probs)):
        raise HTTPException(500, "The model returned an invalid result.")
    return decide(probs, M.novelty_score(feat))
