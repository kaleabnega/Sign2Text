"""Match the training notebook's RGB, handedness, centering and scale."""

from contextlib import contextmanager

import cv2
import numpy as np


def features(results) -> np.ndarray:
    hands = np.zeros((2, 21, 3), dtype=np.float32)
    for points, side in zip(results.multi_hand_landmarks or (), results.multi_handedness or ()):
        coords = np.array([(p.x, p.y, p.z) for p in points.landmark], dtype=np.float32)
        coords -= coords.mean(axis=0)
        slot = 0 if side.classification[0].label.lower() == "left" else 1
        hands[slot] = coords / (np.linalg.norm(coords) + 1e-6)
    return hands.ravel()


@contextmanager
def detector():
    import mediapipe as mp

    with mp.solutions.hands.Hands(
        max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7,
    ) as hands:
        def extract(bgr):
            return features(hands.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

        extract.reset = hands.reset
        yield extract


def _rgb(frame, limit=640):
    """Bound the work per detector, preserving the input aspect ratio."""
    height, width = frame.shape[:2]
    if max(height, width) > limit:
        scale = limit / max(height, width)
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _signer_box(shape, face):
    """Square covering the head and upper body, clipped to the source."""
    height, width = shape
    box = face.location_data.relative_bounding_box
    cx = (box.xmin + box.width / 2) * width
    cy = (box.ymin + box.height / 2) * height
    # Keep room on both sides for extended arms. Avoid magnifying tiny
    # uncertain detections beyond the camera's useful detail.
    side = min(height, width, max(192, round(5.5 * box.width * width)))
    left = min(width - side, max(0, round(cx - 0.5 * side)))
    top = min(height - side, max(0, round(cy - 0.36 * side)))
    return left, top, side


class _LiveDetector:
    """Use face position to enlarge distant hands before palm detection."""

    SEARCH_INTERVAL = 6

    def __init__(self, faces, hands):
        self.faces = faces
        self.hands = hands
        self.shape = None

    def reset(self):
        if self.shape is not None:
            self.hands.reset()
        self.shape = None
        self.box = None
        self.geometry = []
        self.until_search = self.misses = 0

    def __call__(self, bgr):
        shape = bgr.shape[:2]
        if self.shape != shape:
            self.reset()
            self.shape = shape
        # Small inputs (including the 256px reference videos) are already
        # near the palm detector's native size. Keep their full field of view.
        if self.until_search == 0 and min(shape) > 300:
            faces = self.faces.process(_rgb(bgr)).detections
            if faces:
                face = max(faces, key=lambda f: f.location_data.relative_bounding_box.width)
                self.box = _signer_box(shape, face)
                self.misses = 0
            else:
                self.misses += 1
                # A hand crossing the face should not immediately move the
                # crop. After two misses allow a hands-only view again.
                if self.misses >= 2:
                    self.box = None
            self.until_search = self.SEARCH_INTERVAL
        if self.until_search:
            self.until_search -= 1
        if self.box:
            left, top, side = self.box
            bgr = bgr[top:top + side, left:left + side]
        results = self.hands.process(_rgb(bgr))
        # Save uncentered geometry separately. Classifier features discard location.
        left, top = self.box[:2] if self.box else (0, 0)
        h, w = bgr.shape[:2]
        self.geometry = [
            np.array([(left + p.x*w, top + p.y*h, p.z*w) for p in hand.landmark])
            for hand in results.multi_hand_landmarks or ()
        ]
        return features(results)


@contextmanager
def live_detector():
    """Open one CPU tracker for live frames. Never substitute stale landmarks."""
    import mediapipe as mp

    with (
        mp.solutions.face_detection.FaceDetection(model_selection=1) as faces,
        mp.solutions.hands.Hands(
            max_num_hands=2, min_detection_confidence=0.55, min_tracking_confidence=0.55,
        ) as hands,
    ):
        yield _LiveDetector(faces, hands)
