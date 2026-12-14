"""Compare the bundled and retrained hand models on the same signer recordings."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from sign2text.landmarks import detector
from sign2text.model import Classifier
from .candidate import Candidate, UNKNOWN
from .extract import ARTIFACTS, SAMPLE_HZ, sample_clip
from .train import evaluate, resample


def compare(root, bundled, candidate):
    if candidate.holistic or candidate.labels != bundled.labels:
        raise ValueError("Use a hands-only candidate matching the bundled labels")
    labels = [*bundled.labels, UNKNOWN]
    paths = sorted(root.glob("*/*.mp4"))
    if {p.parent.name for p in paths} != set(labels):
        raise ValueError("Expected one signer directory with each known label and UNKNOWN")
    x, y = [], []
    for i, path in enumerate(paths, 1):
        # Fresh tracking state for each clip. Both classifiers see exactly the
        # same frames, including clips that fail the hand-coverage gate.
        with detector() as observe:
            x.append(resample(sample_clip(path, observe)))
        y.append(labels.index(path.parent.name))
        if i % 10 == 0 or i == len(paths):
            print(f"Processed {i}/{len(paths)} recordings", file=sys.stderr, flush=True)
    data = np.stack(x), np.asarray(y)
    threshold = 0.90
    return dict(signer=root.name, signer_disjoint="unknown", sample_hz=SAMPLE_HZ,
                threshold=threshold, recordings=len(paths),
                bundled=evaluate(bundled, data, labels, threshold),
                candidate=evaluate(candidate, data, labels, threshold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signer", type=Path, help="one signer's LABEL/recording.mp4 folders")
    parser.add_argument("--candidate", type=Path, default=ARTIFACTS / "hands.pt")
    parser.add_argument("--output", type=Path, help="optional new JSON report file")
    args = parser.parse_args()
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Choose a new output file in an existing directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    report = compare(args.signer, Classifier(), Candidate(args.candidate))
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
