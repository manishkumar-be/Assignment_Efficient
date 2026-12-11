"""
Build an 11th training class, "unfamiliar", from public datasets (TensorFlow Datasets), plus a
separate hold-out set of DIFFERENT image types for honest testing.

    python make_unfamiliar_class.py \
        --out /content/drive/MyDrive/Dataset/unfamiliar \
        --holdout-out /content/unknown_holdout

Training images (--out, about 2,600 by default, similar to one animal class):
    Caltech-101   objects, vehicles, food, people, scenes, non-trained animals   (~130 MB)
    DTD           textures and surfaces                                          (~600 MB)
    Oxford Flowers 102                                                           (~330 MB)
    Imagenette    church, garbage truck, chainsaw, golf ball, fish ...           (~330 MB)
Categories that overlap the 10 animal classes (butterfly, elephant, dalmatian, rooster,
cartoon cat/dog, English springer dog) are never used.

Hold-out (--holdout-out): about 25% of the Caltech categories plus two Imagenette classes,
none of which go into training. Test on it with:
    python evaluate_unknown.py --known <test split> --unknown /content/unknown_holdout
A source that fails to download is skipped with a warning; the rest still runs.
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

from make_unknown_set import OTHER_ANIMALS, OVERLAP

# Imagenette synset ids (tfds label names) -> readable names; the dog class is excluded
IMAGENETTE = {"n01440764": "tench_fish", "n02979186": "cassette_player", "n03000684": "chain_saw",
              "n03028079": "church", "n03394916": "french_horn", "n03417042": "garbage_truck",
              "n03425413": "gas_pump", "n03445777": "golf_ball", "n03888605": "parachute"}
IMAGENETTE_HOLDOUT = {"church", "parachute"}


def save(arr, path):
    img = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max(img.size) > 800:                       # keep files small; the model uses 260 px
        img.thumbnail((800, 800))
    img.save(path, quality=90)


def by_label(tfds, name, split):
    ds, info = tfds.load(name, split=split, with_info=True, shuffle_files=False)
    names = info.features["label"].names
    groups = {}
    for ex in tfds.as_numpy(ds):
        groups.setdefault(names[int(ex["label"])], []).append(ex["image"])
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the new class folder, e.g. Dataset/unfamiliar")
    ap.add_argument("--holdout-out", default="unknown_holdout")
    ap.add_argument("--caltech-per-class", type=int, default=45)
    ap.add_argument("--dtd-per-class", type=int, default=12)
    ap.add_argument("--flowers", type=int, default=350)
    ap.add_argument("--imagenette-per-class", type=int, default=110)
    ap.add_argument("--holdout-per-class", type=int, default=25)
    a = ap.parse_args()

    import tensorflow_datasets as tfds
    rng = random.Random(42)
    out, hold = Path(a.out), Path(a.holdout_out)
    out.mkdir(parents=True, exist_ok=True)
    (hold / "objects").mkdir(parents=True, exist_ok=True)
    (hold / "other_animals").mkdir(parents=True, exist_ok=True)
    counts = {}

    def add(source, n):
        counts[source] = counts.get(source, 0) + n

    # --- Caltech-101: 75% of categories -> training, 25% -> hold-out
    try:
        groups = {k.lower(): v for k, v in by_label(tfds, "caltech101", "train+test").items()
                  if k.lower() not in OVERLAP}
        cats = sorted(groups)
        rng.shuffle(cats)
        held = set(c for c in cats[:len(cats) // 4] if not c.startswith("background"))
        for c in sorted(groups):
            imgs = groups[c]
            rng.shuffle(imgs)
            if c in held:
                sub = "other_animals" if c in OTHER_ANIMALS else "objects"
                for i, im in enumerate(imgs[:a.holdout_per_class]):
                    save(im, hold / sub / f"caltech_{c}_{i:03d}.jpg")
                add("holdout: caltech", min(len(imgs), a.holdout_per_class))
            else:
                for i, im in enumerate(imgs[:a.caltech_per_class]):
                    save(im, out / f"caltech_{c}_{i:03d}.jpg")
                add("caltech101", min(len(imgs), a.caltech_per_class))
        print(f"Caltech-101: {len(held)} categories held out for testing: {', '.join(sorted(held))}")
    except Exception as e:
        print(f"WARNING: Caltech-101 skipped ({e})")

    # --- DTD textures
    try:
        for c, imgs in sorted(by_label(tfds, "dtd", "train+validation+test").items()):
            rng.shuffle(imgs)
            for i, im in enumerate(imgs[:a.dtd_per_class]):
                save(im, out / f"dtd_{c}_{i:03d}.jpg")
            add("dtd", min(len(imgs), a.dtd_per_class))
    except Exception as e:
        print(f"WARNING: DTD skipped ({e})")

    # --- Oxford Flowers 102
    try:
        ds = tfds.load("oxford_flowers102", split="train+validation+test", shuffle_files=False)
        n = 0
        for i, ex in enumerate(tfds.as_numpy(ds)):
            if n >= a.flowers:
                break
            if i % 3 == 0:                          # spread across species
                save(ex["image"], out / f"flower_{i:05d}.jpg")
                n += 1
        add("oxford_flowers102", n)
    except Exception as e:
        print(f"WARNING: Oxford Flowers skipped ({e})")

    # --- Imagenette (dog class excluded); church + parachute -> hold-out
    try:
        groups = by_label(tfds, "imagenette/320px-v2", "train+validation")
        for syn, imgs in sorted(groups.items()):
            name = IMAGENETTE.get(syn)
            if name is None:                        # the English springer (dog) class
                continue
            rng.shuffle(imgs)
            if name in IMAGENETTE_HOLDOUT:
                for i, im in enumerate(imgs[:a.holdout_per_class * 2]):
                    save(im, hold / "objects" / f"imagenette_{name}_{i:03d}.jpg")
                add("holdout: imagenette", min(len(imgs), a.holdout_per_class * 2))
            else:
                for i, im in enumerate(imgs[:a.imagenette_per_class]):
                    save(im, out / f"imagenette_{name}_{i:03d}.jpg")
                add("imagenette", min(len(imgs), a.imagenette_per_class))
    except Exception as e:
        print(f"WARNING: Imagenette skipped ({e})")

    train_total = sum(v for k, v in counts.items() if not k.startswith("holdout"))
    hold_total = sum(v for k, v in counts.items() if k.startswith("holdout"))
    for k, v in counts.items():
        print(f"  {k:22s} {v}")
    print(f"training class '{out.name}': {train_total} images in {out}")
    print(f"hold-out test set: {hold_total} images in {hold} (never used for training)")


if __name__ == "__main__":
    main()
