"""The Kaggle architecture, with the original state-dict keys."""
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = 0.9437

class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.embedding = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.embedding(x)
        return F.normalize(x, dim=1)


def load_model():
    folder = ROOT / "models"
    config = json.loads((folder / "config.json").read_text())
    if config["image_size"] != 112 or config["embedding_size"] != 128:
        raise ValueError("Expected image_size 112 and embedding_size 128")
    model = SiameseNetwork()
    weights = torch.load(folder / "siamese_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.eval()


@torch.inference_mode()
def embed(model, crops):
    images = [im.convert("RGB").resize((112, 112), Image.Resampling.BILINEAR) for im in crops]
    pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()
    return model((pixels / 255 - 0.5) / 0.5).numpy()


def unit(vector):
    v = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(v)
    if v.shape != (128,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid gallery vector")
    return v / norm


def read_gallery(path):
    data = json.loads(path.read_text(encoding="utf8"))
    result = {}
    for name, item in data.items():
        if isinstance(item, list):
            item = {"embedding": item, "photos": None}
        result[name] = dict(embedding=unit(item["embedding"]).tolist(), photos=item.get("photos"))
    return result


def match(query, gallery, threshold):
    if not gallery:
        return dict(name="Unknown", similarity=None, distance=None, confidence=None)
    vectors = np.asarray([item["embedding"] for item in gallery.values()], dtype=np.float32)
    scores = vectors @ query
    index = int(scores.argmax())
    score = float(np.clip(scores[index], -1, 1))
    name = list(gallery)[index] if score >= threshold else "Unknown"
    return dict(name=name, similarity=score, distance=float(np.linalg.norm(query - vectors[index])),
                confidence=round(100 * max(0, score), 2))
