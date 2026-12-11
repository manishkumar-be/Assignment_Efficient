"""
Build novelty.npz: lets the web app say "Unknown" for images that look nothing like
your training photos (a car, a toaster, random noise), even when the softmax is confident.

Run once where your dataset is (Colab with GPU is fastest):
    python build_novelty.py --model animal_classifier.keras --data /content/drive/MyDrive/Dataset

--data is the folder with one sub-folder per class (butterfly/, cat/, ...).
Then put novelty.npz next to app.py and model.tflite and redeploy.

How it works: for each class, up to --per-class photos become the "memory"; up to --calib
other photos are used to measure how far normal photos of known animals are from that
memory (distance to the 5th-nearest memory photo). The distance that 95% of them stay
under becomes the unknown threshold. If you kept a validation split during training,
pass it with --calib-data: photos the model never trained on give a more honest threshold.
"""
import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
import numpy as np
from PIL import Image, ImageOps

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
K = 5


def images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXT)


def load(path, size):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32)


def feature_model(model):
    for layer in model.layers:
        if type(layer).__name__ in ("GlobalAveragePooling2D", "GlobalMaxPooling2D"):
            return keras.Model(model.input, layer.output)
    raise SystemExit("no global pooling layer found in the model")


def embed(fm, paths, size, batch=32):
    out = []
    for i in range(0, len(paths), batch):
        x = np.stack([load(p, size) for p in paths[i:i + batch]])
        out.append(np.asarray(fm(x, training=False)))
        print(f"  {min(i + batch, len(paths))}/{len(paths)}", end="\r")
    print()
    f = np.concatenate(out).astype(np.float32)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)


def knn_dist(q, bank, k=K):
    sims = q @ bank.T
    return 1.0 + np.partition(-sims, k - 1, axis=1)[:, k - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="animal_classifier.keras")
    ap.add_argument("--data", required=True, help="folder with one sub-folder per class")
    ap.add_argument("--calib-data", help="optional held-out folder, same layout")
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--calib", type=int, default=100)
    ap.add_argument("--keep", type=float, default=0.95,
                    help="share of normal known photos that must NOT be called unknown")
    ap.add_argument("--exclude", default="unfamiliar",
                    help="class folder to leave out of the memory (the 11th 'unfamiliar' class)")
    ap.add_argument("--batch", type=int, default=32, help="lower it if you run out of memory")
    ap.add_argument("--out", default="novelty.npz")
    a = ap.parse_args()

    model = keras.models.load_model(a.model, compile=False)
    size = model.input_shape[1]
    fm = feature_model(model)
    rng = random.Random(0)
    bank_paths, calib_paths = [], []
    skip = a.exclude.lower()
    for d in sorted(p for p in Path(a.data).iterdir() if p.is_dir() and p.name.lower() != skip):
        ps = images(d)
        rng.shuffle(ps)
        bank_paths += ps[:a.per_class]
        if not a.calib_data:
            calib_paths += ps[a.per_class:a.per_class + a.calib]
    if a.calib_data:
        for d in sorted(p for p in Path(a.calib_data).iterdir()
                        if p.is_dir() and p.name.lower() != skip):
            ps = images(d)
            rng.shuffle(ps)
            calib_paths += ps[:a.calib]
    print(f"memory: {len(bank_paths)} photos, calibration: {len(calib_paths)} photos")

    bank = embed(fm, bank_paths, size, a.batch)
    d_cal = knn_dist(embed(fm, calib_paths, size, a.batch), bank)
    threshold = float(np.quantile(d_cal, a.keep))
    np.savez_compressed(a.out, bank=bank.astype(np.float16), threshold=threshold, k=K)

    # quick sanity check: random-noise images should land above the threshold
    noise = np.random.default_rng(0).integers(0, 255, (4, size, size, 3)).astype(np.float32)
    nf = np.asarray(fm(noise, training=False))
    nf = nf / (np.linalg.norm(nf, axis=1, keepdims=True) + 1e-12)
    flagged = (knn_dist(nf, bank) > threshold).mean()
    print(f"unknown threshold: {threshold:.4f}  (random-noise images flagged unknown: {flagged:.0%})")
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
