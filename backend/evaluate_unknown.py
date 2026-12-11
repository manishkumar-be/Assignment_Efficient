"""
Check how the website's decisions work on real photos: uses the same model.tflite,
novelty.npz, thresholds and decision rules as app.py.

    python evaluate_unknown.py --known /content/Animal_Project/test --unknown /content/unknown_images

--known    folder with one sub-folder per trained class (e.g. the notebook's test split)
--unknown  folder of unfamiliar images; each sub-folder is reported separately
           (e.g. unknown_images/objects and unknown_images/other_animals)

Prints, for each group, how many images became known / uncertain / unknown, and suggests a
novelty threshold. With --set-threshold X it writes X into novelty.npz (then commit the file).
"""
import argparse
from pathlib import Path

import numpy as np

import app as A

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def images(folder, limit=None):
    ps = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXT)
    if limit and len(ps) > limit:
        ps = [ps[i] for i in np.linspace(0, len(ps) - 1, limit).astype(int)]
    return ps


def run(paths, truth=None):
    stats = {"known": 0, "uncertain": 0, "unknown": 0, "correct_known": 0, "failed": 0}
    scores = []
    for i, p in enumerate(paths):
        try:
            x = A.prepare(p.read_bytes(), A.M.size)
        except Exception:
            stats["failed"] += 1
            continue
        probs, feat = A.M.run(x)
        nov = A.M.novelty_score(feat)
        r = A.decide(probs, nov)
        stats[r["status"]] += 1
        if r["status"] == "known" and truth is not None and r["label"] == truth[i]:
            stats["correct_known"] += 1
        if nov is not None:
            scores.append(nov)
    return stats, np.array(scores)


def line(name, s):
    n = s["known"] + s["uncertain"] + s["unknown"]
    if n == 0:
        return f"{name:22s} no readable images"
    extra = (f"  (known & correct: {s['correct_known'] / max(s['known'], 1):.1%})"
             if s["correct_known"] else "")
    return (f"{name:22s} {n:5d} imgs | known {s['known'] / n:6.1%} | review {s['uncertain'] / n:6.1%}"
            f" | unknown {s['unknown'] / n:6.1%}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--known", required=True)
    ap.add_argument("--unknown", required=True)
    ap.add_argument("--max-per-group", type=int, default=600, help="speed limit per group")
    ap.add_argument("--set-threshold", type=float, help="write this novelty threshold into novelty.npz")
    a = ap.parse_args()

    A.M.load()
    if A.M.errors:
        raise SystemExit("model not loaded: " + "; ".join(A.M.errors))
    if A.M.novelty is None:
        raise SystemExit("novelty.npz missing or unusable: " + "; ".join(A.M.warnings))
    print(f"thresholds: known >= {A.KNOWN_MIN:.0%}, unknown < {A.UNKNOWN_BELOW:.0%}, "
          f"novelty > {A.M.novelty['threshold']:.4f}\n")

    known_paths, truth = [], []
    unf = A.UNFAMILIAR_CLASS
    for d in sorted(p for p in Path(a.known).iterdir() if p.is_dir() and p.name.lower() != unf):
        ps = images(d, a.max_per_group // 10 + 1)
        known_paths += ps
        truth += [d.name.lower()] * len(ps)
    ks, kscore = run(known_paths, truth)
    print(line("KNOWN animals", ks))

    groups = [d for d in sorted(Path(a.unknown).iterdir()) if d.is_dir()] or [Path(a.unknown)]
    if (Path(a.known) / unf).is_dir():          # the trained "unfamiliar" class's test images
        groups.append(Path(a.known) / unf)
    uscore_all = []
    for g in groups:
        us, uscore = run(images(g, a.max_per_group))
        uscore_all.append(uscore)
        print(line(f"UNKNOWN {g.name}", us))
    uscore = np.concatenate(uscore_all) if uscore_all else np.array([])

    if len(kscore) and len(uscore):
        print("\nnovelty threshold options (share of known animals kept / unknown images caught):")
        cur = A.M.novelty["threshold"]
        for t in sorted(set(np.round(np.quantile(kscore, [0.90, 0.93, 0.95, 0.97, 0.99]), 4)) | {round(cur, 4)}):
            mark = "  <- current" if abs(t - cur) < 1e-4 else ""
            print(f"  {t:.4f}: keeps {(kscore <= t).mean():6.1%} of animals, "
                  f"catches {(uscore > t).mean():6.1%} of unknown{mark}")

    if a.set_threshold is not None:
        path = A.HERE / "novelty.npz"
        z = dict(np.load(path))
        z["threshold"] = np.float64(a.set_threshold)
        np.savez_compressed(path, **z)
        print(f"\nwrote threshold {a.set_threshold} into {path}; commit/upload this file to apply it")


if __name__ == "__main__":
    main()
