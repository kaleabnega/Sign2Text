"""One inference contract for the laptop pipeline and the landmark API."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

ARSL_DIR = Path(__file__).resolve().parents[1] / "sign-language-detection" / "arsl-word-level-detection"
CACHE = ARSL_DIR / "cache"
FRAMES = 32
FEATURES = 2 * 21 * 3


@dataclass(frozen=True)
class Prediction:
    prediction: str
    confidence: float
    scores: list[float]


class TemporalConvNet(nn.Module):
    """Layer names and order match the KArSL notebook checkpoint."""

    def __init__(self, classes: int):
        super().__init__()
        layers = []
        channels = FEATURES
        for width in (128, 256):
            layers.extend([
                nn.Conv1d(channels, width, 3, padding=1),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Dropout(0.3),
            ])
            channels = width
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels, classes)

    def forward(self, x):
        return self.classifier(self.encoder(x.transpose(1, 2)).mean(dim=-1))


class Classifier:
    def __init__(self, cache: Path = CACHE):
        mapping = json.loads((cache / "label_map.json").read_text(encoding="utf-8"))
        if (not isinstance(mapping, dict) or not mapping
                or any(not k.strip() or type(v) is not int for k, v in mapping.items())
                or sorted(mapping.values()) != list(range(len(mapping)))):
            raise ValueError("Expected one label per consecutive class index starting at zero")
        self.labels = sorted(mapping, key=mapping.get)
        self.network = TemporalConvNet(len(self.labels))
        weights = torch.load(cache / "arsl_tcn.pt", map_location="cpu", weights_only=True)
        self.network.load_state_dict(weights)
        self.network.eval()

    @torch.inference_mode()
    def predict(self, sequence) -> Prediction:
        try:
            frames = np.asarray(sequence, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Expected a rectangular array of landmark coordinates") from exc
        if frames.shape != (FRAMES, FEATURES) or not np.isfinite(frames).all():
            raise ValueError(f"Expected {FRAMES} frames of {FEATURES} finite coordinates")
        if not frames.any():
            raise ValueError("No hands detected")
        logits = self.network(torch.from_numpy(frames).unsqueeze(0))
        scores = logits.softmax(dim=1)[0]
        if not scores.isfinite().all():
            raise ValueError("Invalid model scores, check landmark values")
        index = int(scores.argmax())
        return Prediction(self.labels[index], float(scores[index]), scores.tolist())
