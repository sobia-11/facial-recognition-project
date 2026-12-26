"""Optional local C4 plots using the notebook's test identities. Keep outputs private."""
import sys
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from PIL import Image
from backend.model import load_model, ROOT, embed


def split(people):
    # Same two seeded ShuffleSplit permutations as the notebook.
    def shuffle(items, fraction):
        order = np.random.RandomState(42).permutation(len(items))
        cut = int(np.ceil(fraction * len(items)))
        return [items[i] for i in order[cut:]], [items[i] for i in order[:cut]]
    _, rest = shuffle(people, .30)
    return shuffle(rest, .50)[1]


def report(root):
    import matplotlib.pyplot as plt
    folders = [p for p in sorted(root.iterdir()) if p.is_dir() and len(list(p.glob("*.jpg"))) >= 2]
    if len(folders) != 1680:
        raise ValueError("Expected 1,680 multi-image folders under lfw-deepfunneled")
    model = load_model()
    threshold = json.loads((ROOT / "results/threshold.json").read_text())["threshold"]
    photos, vectors, pairs, first = [], [], [], []
    for folder in split(folders):
        images = [Image.open(p).convert("RGB") for p in sorted(folder.glob("*.jpg"))[:5]]
        start = len(photos)
        first.append(start)
        photos.extend(images)
        vectors.extend(embed(model, images))
        pairs.extend((a,b,True) for a,b in combinations(range(start,len(photos)),2))
    pairs.extend((a,b,False) for a,b in combinations(first,2))
    groups = {True:[], False:[]}
    examples = {}
    for a,b,same in pairs:
        score = float(vectors[a] @ vectors[b])
        groups[same].append(np.linalg.norm(vectors[a]-vectors[b]))
        examples.setdefault((same,score >= threshold), (a,b,score))
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    for same, distances in groups.items():
        plt.hist(distances, bins=45, density=True, alpha=.55, label="Same" if same else "Different")
    plt.axvline(np.sqrt(2-2*threshold), color="black", linestyle="--")
    plt.xlabel("Euclidean distance")
    plt.legend()
    plt.savefig(out / "distance.png")
    fig, axes = plt.subplots(2,2,figsize=(10,7))
    for ax,key in zip(axes.flat, [(True,True),(True,False),(False,False),(False,True)]):
        ax.axis("off")
        if key in examples:
            a,b,score = examples[key]
            ax.imshow(np.hstack([np.asarray(photos[a]),np.asarray(photos[b])]))
            ax.set_title(f"Actual same = {key[0]} | Accepted = {key[1]} | {score:.4f}")
    fig.tight_layout()
    fig.savefig(out / "examples.png")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
