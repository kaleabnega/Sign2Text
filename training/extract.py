"""Extract compact per-frame hand, body and facial features from labeled videos."""
import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from multiprocessing.util import Finalize
from pathlib import Path

import cv2
import numpy as np

ARTIFACTS = Path(__file__).parent / "artifacts"
SAMPLE_HZ = 16
# Position of nose, shoulders, elbows and wrists in shoulder-relative units.
POSE = (0, 11, 12, 13, 14, 15, 16)
# Inner / outer eyebrows, eye apertures, mouth corners and lip aperture.
FACE = (70, 107, 336, 300, 159, 145, 386, 374, 61, 291, 13, 14)
HAND_DIM = 2 * 21 * 3
DIM = HAND_DIM + 2 * (len(POSE) + len(FACE))
SCHEMA = "holistic-v1"
CAMERA = "camera-hands-v1"


def features(result, aspect=1.0):
    """A missing hand pair must stay all-zero for the recognizer's presence gate."""
    out = np.zeros(DIM, dtype=np.float32)
    for i, hand in enumerate((result.left_hand_landmarks, result.right_hand_landmarks)):
        if hand is None:
            continue
        xyz = np.array([(p.x, p.y, p.z) for p in hand.landmark], dtype=np.float32)
        xyz[:, 1] /= aspect
        xyz -= xyz.mean(axis=0)
        out[i * 63:(i + 1) * 63] = (xyz / (np.linalg.norm(xyz) + 1e-6)).ravel()
    if not out.any() or result.pose_landmarks is None:
        return out

    def points(landmarks, indices):
        return np.array([(landmarks[i].x, landmarks[i].y / aspect) for i in indices],
                        dtype=np.float32)

    body = points(result.pose_landmarks.landmark, POSE)
    center = body[1:3].mean(axis=0)
    span = np.linalg.norm(body[1] - body[2])
    if span < 0.04:
        return out
    start = HAND_DIM
    out[start:start + body.size] = ((body - center) / span).clip(-2, 2).ravel()
    if result.face_landmarks:
        face = points(result.face_landmarks.landmark, FACE)
        face -= face.mean(axis=0)
        out[start + body.size:] = (face / (np.linalg.norm(face) + 1e-6)).ravel()
    return out


def _model():
    import mediapipe as mp
    return mp.solutions.holistic.Holistic(model_complexity=1, smooth_landmarks=False,
                                          enable_segmentation=False)


def _observe(model, bgr):
    if bgr.shape[1] > 640:
        bgr = cv2.resize(bgr, (640, round(bgr.shape[0] * 640 / bgr.shape[1])))
    return features(model.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                    bgr.shape[1] / bgr.shape[0])


@contextmanager
def holistic_detector():
    with _model() as model:
        def extract(frame):
            return _observe(model, frame)

        extract.reset = model.reset
        yield extract


def camera_view(seed):
    """One consistent, off-centre view per clip, varying distance, light and roll."""
    rng = np.random.default_rng(seed)
    side = int(rng.integers(255, 550))
    center = (int(rng.integers(340, 620)), 320)
    angle = rng.uniform(-8, 8)
    gain = rng.uniform(.65, 1.2)
    offset = rng.uniform(0, 24)
    lut = np.clip(np.arange(256) * gain + offset, 0, 255).astype(np.uint8)

    def render(image):
        height, width = image.shape[:2]
        transform = cv2.getRotationMatrix2D((width/2, height/2), angle, side/max(width, height))
        transform[:, 2] += (center[0] - width/2, center[1] - height/2)
        return cv2.warpAffine(cv2.LUT(image, lut), transform, (960, 640),
                              borderValue=(32, 32, 32))

    return render


def _worker(camera=False):
    # MediaPipe graphs are process-local. Reuse them across clips, then close
    # them together when the worker exits.
    global tracker, original
    cv2.setNumThreads(1)
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=10)
    if camera:
        from sign2text.landmarks import detector, live_detector
        tracker = stack.enter_context(live_detector())
        original = stack.enter_context(detector())
    else:
        tracker = stack.enter_context(holistic_detector())


def sample_clip(path, observe):
    """Sample the first frame at or after each 16 Hz tick, retaining missed detections."""
    cap = cv2.VideoCapture(str(path))
    sequence = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Unreadable video or frame rate: {path}")
        i = 0
        while cap.grab():
            if i >= len(sequence) * fps / SAMPLE_HZ:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {path}")
                sequence.append(observe(frame))
            i += 1
    finally:
        cap.release()
    if not sequence:
        raise ValueError(f"No frames in {path}")
    return np.stack(sequence)


def _extract(job):
    path, target = job
    # Reset temporal tracking between recordings, including across signers.
    if target.name.startswith(CAMERA):
        if path.parent.parent.name == "03":
            original.reset()
            sequence = sample_clip(path, original)
        else:
            tracker.reset()
            view = camera_view(int(target.stem[-8:], 16))
            sequence = sample_clip(path, lambda frame: tracker(view(frame)))
    else:
        tracker.reset()
        sequence = sample_clip(path, tracker)
    target.parent.mkdir(exist_ok=True, parents=True)
    # Keep incomplete files outside the training split's filename pattern.
    temp = target.with_name(f".{os.getpid()}.{target.name}")
    np.save(temp, sequence)
    temp.replace(target)
    return target


def jobs(source, dest, schema=SCHEMA):
    for path in sorted(source.glob("*/*/*.mp4")):
        name = path.relative_to(source)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = dest / name.parent / f"{schema}-{digest}.npy"
        if not target.exists():
            yield path, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="signer/label/recording.mp4 tree")
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "features")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--camera-views", action="store_true",
                        help="extract hands in synthetic camera views, keeping signer 03 unmodified")
    args = parser.parse_args()
    if not args.source.is_dir() or args.workers < 1:
        parser.error("provide a directory and a positive worker count")
    todo = list(jobs(args.source, args.output, CAMERA if args.camera_views else SCHEMA))
    print(f"{len(todo)} new recordings", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker, initargs=(args.camera_views,)) as pool:
        for n, target in enumerate(pool.map(_extract, todo), 1):
            if n == len(todo) or n % 10 == 0:
                print(f"{n}/{len(todo)} extracted ({target.parent.parent.name})", flush=True)


if __name__ == "__main__":
    main()
