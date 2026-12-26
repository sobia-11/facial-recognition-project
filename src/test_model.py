"""Independent inference and saved result audit. No training."""
import argparse
import csv
from PIL import Image, ImageOps
import numpy as np
from backend.model import ROOT, DEFAULT, load_model, read_gallery, embed, match


def scores(kind):
    path = ROOT / f"results/{kind}_identification_results.csv"
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return np.array([float(row["Similarity"]) for row in rows])


def audit():
    known, unknown = scores("known"), scores("unknown")
    candidates = np.unique(np.concatenate([known, unknown]))
    # Count scores at or above each candidate without creating a large matrix.
    acceptance = 1 - np.searchsorted(np.sort(known), candidates) / len(known)
    false_acceptance = 1 - np.searchsorted(np.sort(unknown), candidates) / len(unknown)
    index = np.argmax(acceptance - false_acceptance)
    print("Exploratory known/unknown J maximum:", candidates[index])
    print("Default:", DEFAULT, "known accepted:", sum(known >= DEFAULT), "/", len(known),
          "unknown accepted:", sum(unknown >= DEFAULT), "/", len(unknown))
    print("Acceptance does not prove a correct name.")
    print((ROOT / "results/verification_summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Cropped RGB portrait for offline inference")
    parser.add_argument("--gallery", type=str, default=ROOT / "gallery/gallery.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT)
    args = parser.parse_args()
    model = load_model()
    audit()
    with Image.open(args.image) if args.image else Image.new("RGB", (112,112)) as im:
        query = embed(model, [ImageOps.exif_transpose(im)])[0]
    assert query.shape == (128,) and np.isclose(np.linalg.norm(query), 1)
    print("Checkpoint OK. Embedding shape:", query.shape)
    if args.image:
        from pathlib import Path
        gallery = read_gallery(Path(args.gallery))
        print(match(query, gallery, args.threshold))
