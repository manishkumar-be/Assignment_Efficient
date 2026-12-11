"""
Build a folder of "unfamiliar" test images from Caltech-101 (downloaded by TensorFlow Datasets).

    python make_unknown_set.py --out /content/unknown_images --per-class 20

Creates:
    unknown_images/objects/        everyday objects, vehicles, food, plants, people, scenes
                                   (should come back as "Unfamiliar object")
    unknown_images/other_animals/  animals that are NOT among the 10 classes, e.g. kangaroo,
                                   llama, panda, crab (harder: they look more like animals)

Caltech-101 categories that overlap the 10 trained classes (butterfly, elephant, dalmatian,
rooster, cartoon cat/dog) are left out, so every image saved here is genuinely unknown.
Download is about 131 MB. Works in Google Colab (tensorflow-datasets is preinstalled there).
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

# overlap with the trained classes -> never used as "unknown"
OVERLAP = {"butterfly", "elephant", "dalmatian", "rooster", "garfield", "snoopy"}
OTHER_ANIMALS = {
    "ant", "bass", "beaver", "brontosaurus", "cougar_body", "cougar_face", "crab", "crayfish",
    "crocodile", "crocodile_head", "dolphin", "dragonfly", "emu", "flamingo", "flamingo_head",
    "gerenuk", "hawksbill", "hedgehog", "ibis", "kangaroo", "leopards", "llama", "lobster",
    "mayfly", "nautilus", "octopus", "okapi", "panda", "pigeon", "platypus", "rhino",
    "scorpion", "sea_horse", "starfish", "stegosaurus", "tick", "trilobite", "wild_cat",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="unknown_images")
    ap.add_argument("--per-class", type=int, default=20, help="images kept per Caltech category")
    ap.add_argument("--no-background", action="store_true",
                    help="skip Caltech's random 'background' clutter images")
    a = ap.parse_args()

    import tensorflow_datasets as tfds
    ds, info = tfds.load("caltech101", split="train+test", with_info=True, shuffle_files=False)
    names = info.features["label"].names
    out = Path(a.out)
    (out / "objects").mkdir(parents=True, exist_ok=True)
    (out / "other_animals").mkdir(parents=True, exist_ok=True)

    rng = random.Random(0)
    by_class = {}
    for ex in tfds.as_numpy(ds):
        name = names[int(ex["label"])].lower()
        if name in OVERLAP or (a.no_background and name.startswith("background")):
            continue
        by_class.setdefault(name, []).append(ex["image"])

    counts = {"objects": 0, "other_animals": 0}
    for name, imgs in sorted(by_class.items()):
        rng.shuffle(imgs)
        group = "other_animals" if name in OTHER_ANIMALS else "objects"
        for i, arr in enumerate(imgs[:a.per_class]):
            img = Image.fromarray(np.asarray(arr, dtype=np.uint8))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(out / group / f"{name}_{i:03d}.jpg", quality=92)
            counts[group] += 1

    print(f"saved {counts['objects']} object images and {counts['other_animals']} other-animal "
          f"images to {out}/  (skipped overlapping classes: {', '.join(sorted(OVERLAP))})")


if __name__ == "__main__":
    main()
