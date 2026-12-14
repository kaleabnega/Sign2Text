"""Train an opt-in temporal candidate, then measure on an untouched split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sign2text.model import CACHE, FRAMES, Classifier
from .candidate import HANDS, UNKNOWN, Candidate, TemporalModel
from .extract import CAMERA, DIM, HAND_DIM, SCHEMA


def resample(frames):
    return frames[np.linspace(0, len(frames) - 1, FRAMES).astype(int)]


def split_features(root, labels, held_out, schema=SCHEMA):
    """Validate signer separation and keep all held-out clips, even tracker failures."""
    groups = {"train": [], "test": []}
    seen = set()
    dim = HAND_DIM if schema == CAMERA else DIM
    for file in sorted(root.glob(f"*/*/{schema}-*.npy")):
        signer, label, key = file.relative_to(root).parts
        if key in seen:
            raise ValueError("Duplicate recording in feature tree")
        seen.add(key)
        frames = np.load(file, allow_pickle=False)
        if (frames.ndim != 2 or frames.shape[1] != dim or not len(frames)
                or not np.isfinite(frames).all() or label not in labels):
            raise ValueError(f"Invalid feature file or label: {file}")
        sampled = resample(frames)
        groups["test" if signer == held_out else "train"].append((sampled, labels.index(label)))
    result = []
    for key, examples in groups.items():
        if {i for _, i in examples} != set(range(len(labels))):
            raise ValueError(f"All labels must be represented in {key} split, including UNKNOWN")
        result.append((np.stack([x for x, _ in examples]), np.array([i for _, i in examples])))
    return result


def augment(x):
    """Vary gesture alignment, camera roll and tracking dropouts. Never fill missing hands."""
    count, length, _ = x.shape
    start = torch.randint(0, 4, (count, 1))
    end = length - 1 - torch.randint(0, 4, (count, 1))
    timeline = (start + (end - start) * torch.linspace(0, 1, length)).round().long()
    out = x[torch.arange(count)[:, None], timeline].clone()
    angle = (torch.rand(count, 1, 1) - 0.5) * 0.35
    c, s = angle.cos(), angle.sin()
    # Apply the same small rotation to every point and frame in each recording.
    for section, coords in ((out[:, :, :HAND_DIM], 3), (out[:, :, HAND_DIM:], 2)):
        a, b = section[:, :, 0::coords], section[:, :, 1::coords]
        a[:], b[:] = a * c - b * s, a * s + b * c
    out += torch.randn_like(out) * 0.005 * (out != 0)
    drop = torch.rand(count, length) < 0.075
    out[drop] = 0
    return out


def fit(data, labels, epochs, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(data[0], dtype=torch.float32)
    y = torch.as_tensor(data[1], dtype=torch.long)
    if (x.ndim != 3 or x.shape[1] != FRAMES or x.shape[2] not in (DIM, HAND_DIM)
            or not x.isfinite().all() or y.shape != (len(x),)
            or (y < 0).any() or (y >= len(labels)).any()):
        raise ValueError("Invalid training sequences or labels")
    # Do not teach the model to infer the label from a failed hand detection.
    usable = x[:, :, :HAND_DIM].any(-1).sum(-1) >= FRAMES * 0.65
    x, y = x[usable], y[usable]
    if len(y.unique()) != len(labels):
        raise ValueError("Each class needs train examples with enough visible hands")
    network = TemporalModel(x.shape[-1], len(labels))
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    weights = torch.bincount(y).float().rsqrt()
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(48):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(network(augment(x[batch])), y[batch], weight=weights)
            loss.backward()
            optimizer.step()
        schedule.step()
    return network.eval(), len(y)


def evaluate(model, data, labels, threshold=0.9):
    """Include abstentions in the denominator and measure false accepts on real negatives."""
    known = correct = wrong = unknown = false_accept = 0
    decisions = {}
    for sequence, index in zip(*data, strict=True):
        truth = labels[index]
        present = np.any(sequence[:, :HAND_DIM], axis=1).sum()
        result = model.predict(sequence) if present >= FRAMES * 0.65 else None
        word = (result.prediction if result and result.confidence >= threshold
                and result.prediction != UNKNOWN else "silent")
        row = decisions.setdefault(truth, {})
        row[word] = row.get(word, 0) + 1
        if truth == UNKNOWN:
            unknown += 1
            false_accept += word != "silent"
        else:
            known += 1
            correct += truth == word
            wrong += word not in ("silent", truth)
    return dict(known=known, correct=correct, wrong=wrong, missed=known - correct - wrong,
                unknown=unknown, false_accept=false_accept, confusion=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path)
    source.add_argument("--camera-views", type=Path,
                        help="combine new camera-view hand features with the cached hand training set")
    source.add_argument("--cached-hands", action="store_true", help="Use bundled train and val landmarks")
    parser.add_argument("--held-out", default="03", help="Signer reserved for evaluation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.suffix != ".pt" or args.output.exists() or report_path.exists() or args.epochs < 1:
        parser.error("Choose a new .pt path and a positive epoch count")
    if args.camera_views and args.held_out != "03":
        parser.error("Camera-view extraction reserves signer 03 for the original-view evaluation")
    torch.set_num_threads(1)
    baseline = Classifier()
    labels = list(baseline.labels)
    if args.camera_views:
        labels.append(UNKNOWN)
        schema = HANDS
        views, test = split_features(args.camera_views, labels, args.held_out, CAMERA)
        train = tuple(np.concatenate((np.load(CACHE / f"train_{field}.npy"), extra))
                      for field, extra in zip(("sequences", "labels"), views, strict=True))
        split = {"held_out": args.held_out, "signer_disjoint": "unknown", "augmentation": CAMERA}
    elif args.features:
        labels.append(UNKNOWN)
        schema = SCHEMA
        train, test = split_features(args.features, labels, args.held_out)
        split = {"held_out": args.held_out, "signer_disjoint": True}
    else:
        schema = HANDS
        train, test = [tuple(np.load(CACHE / f"{s}_{field}.npy")
                             for field in ("sequences", "labels")) for s in ("train", "val")]
        split = {"held_out": "cached val", "signer_disjoint": "unknown"}
    network, usable = fit(train, labels, args.epochs, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        torch.save(dict(schema=schema, labels=labels, weights=network.state_dict()), out)
    model = Candidate(args.output)
    report = dict(schema=schema, seed=args.seed, epochs=args.epochs, split=split, threshold=0.9,
                  train_total=len(train[1]), train_used=usable, candidate=evaluate(model, test, labels))
    if schema == HANDS:
        report["bundled"] = evaluate(baseline, test, labels)
    with report_path.open("x") as out:
        json.dump(report, out, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
