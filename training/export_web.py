"""Export the live hand model for the browser demo in docs/.

python -m training.export_web [--weights PATH] [--output docs/model.json] [--check docs/model-check.json]

Batch normalization is folded into the preceding convolution, so the browser
runs two dilated 1D convolutions, ReLU, pooling and one linear layer.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from sign2text.model import FRAMES

from .candidate import Candidate

ROOT = Path(__file__).resolve().parents[1]


def fold(conv, bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    weight = conv.weight * scale[:, None, None]
    bias = (conv.bias - bn.running_mean) * scale + bn.bias
    return weight, bias


def encode(tensor):
    data = tensor.detach().cpu().numpy().astype("<f4")
    return {"shape": list(data.shape), "data": base64.b64encode(data.tobytes()).decode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=ROOT / "sign2text/weights/camera-v1.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/model.json")
    parser.add_argument("--check", type=Path, default=ROOT / "docs/model-check.json")
    args = parser.parse_args()

    model = Candidate(args.weights)
    if model.holistic:
        parser.error("The browser demo supports the hand-only model")
    net = model.network
    enc = net.encoder
    w1, b1 = fold(enc[0], enc[1])
    w2, b2 = fold(enc[4], enc[5])
    linear = net.head[1]
    assert enc[0].padding == (1,) and enc[0].dilation == (1,)
    assert enc[4].padding == (2,) and enc[4].dilation == (2,)
    out = {
        "schema": "sign2text-web-v1",
        "source": args.weights.name,
        "frames": FRAMES,
        "features": model.dim,
        "labels": model.labels,
        "layers": {
            "conv1": {"weight": encode(w1), "bias": encode(b1), "padding": 1, "dilation": 1},
            "conv2": {"weight": encode(w2), "bias": encode(b2), "padding": 2, "dilation": 2},
            "linear": {"weight": encode(linear.weight), "bias": encode(linear.bias)},
        },
    }
    args.output.write_text(json.dumps(out, separators=(",", ":")))

    # Reference inputs and PyTorch scores for checking the JavaScript port.
    rng = np.random.default_rng(421)
    cases = []
    for k in range(6):
        x = rng.normal(0, 0.08, (FRAMES, model.dim)).astype(np.float32)
        if k % 2:
            x[:, model.dim // 2:] = 0  # one hand missing
        if k == 4:
            x[:10] = 0  # tracking gap at the start
        with torch.inference_mode():
            probs = net(torch.from_numpy(x)[None]).softmax(1)[0]
        cases.append({"input": encode(torch.from_numpy(x)), "probs": probs.tolist()})
    args.check.write_text(json.dumps({"cases": cases}, separators=(",", ":")))
    print(args.output, args.output.stat().st_size, "bytes;", len(cases), "check cases")


if __name__ == "__main__":
    main()
