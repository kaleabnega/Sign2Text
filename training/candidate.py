"""Optional temporal model with stable label order and an explicit abstention class."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sign2text.model import FRAMES, Prediction

from .extract import DIM, HAND_DIM, SCHEMA

HANDS = "hands-v1"
UNKNOWN = "UNKNOWN"


class TemporalModel(nn.Module):
    """Temporal convolutions on pose changes and absolute hand geometry."""

    def __init__(self, dim, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(dim * 2, 96, 3, padding=1),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(96, 96, 3, padding=2, dilation=2),
            nn.BatchNorm1d(96),
            nn.ReLU(),
        )
        # Preserve coarse order of movement as well as the strongest response.
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96 * 3, classes))

    def forward(self, seq):
        x = seq.transpose(1, 2)
        velocity = torch.diff(x, dim=2, prepend=x[:, :, :1])
        y = self.encoder(torch.cat((x, velocity), dim=1))
        return self.head(torch.cat((y[:, :, :16].mean(2), y[:, :, 16:].mean(2), y.amax(2)), dim=1))


class Candidate:
    """Load an experimental model without modifying the bundled checkpoint."""

    def __init__(self, path: Path):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(bundle, dict) or bundle.get("schema") not in (SCHEMA, HANDS):
            raise ValueError("Unsupported candidate checkpoint")
        self.holistic = bundle["schema"] == SCHEMA
        self.dim = DIM if self.holistic else HAND_DIM
        self.labels = bundle.get("labels")
        if (not isinstance(self.labels, list) or not self.labels
                or any(not isinstance(label, str) or not label.strip() for label in self.labels)
                or len(set(self.labels)) != len(self.labels)):
            raise ValueError("Candidate labels must be unique and nonempty")
        if not isinstance(bundle.get("weights"), dict):
            raise ValueError("Candidate checkpoint must contain network weights")
        self.network = TemporalModel(self.dim, len(self.labels))
        self.network.load_state_dict(bundle["weights"])
        self.network.eval()

    @torch.inference_mode()
    def predict(self, sequence):
        frames = np.asarray(sequence, dtype=np.float32)
        if frames.shape != (FRAMES, self.dim) or not np.isfinite(frames).all():
            raise ValueError(f"Expected {FRAMES} frames of {self.dim} finite coordinates")
        if not frames[:, :HAND_DIM].any():
            raise ValueError("No hands detected")
        probs = self.network(torch.from_numpy(frames).unsqueeze(0)).softmax(1)[0]
        if not probs.isfinite().all():
            raise ValueError("Invalid model scores")
        i = int(probs.argmax())
        return Prediction(self.labels[i], float(probs[i]), probs.tolist())
