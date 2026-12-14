"""Turn overlapping windows of hand landmarks into discrete spoken events."""

import math
from collections import deque

import numpy as np

from .model import FRAMES, Classifier, Prediction


class Recognizer:
    STRIDE = 4
    END_SECONDS = 0.5
    REPEAT_SECONDS = 1.0
    MIN_SECONDS = 0.8
    SAMPLE_RATE = 16

    def __init__(self, model: Classifier, threshold: float = 0.9):
        if not 0 < threshold <= 1:
            raise ValueError("Confidence must be in (0, 1]")
        self.model = model
        self.threshold = threshold
        self.reset()

    def reset(self):
        """Begin a new session. In-session capture stalls are handled by push."""
        self.status = "Waiting for hands"
        self.spoken = None
        self._previous = None
        self._quiet_since = None
        self._clear_segment()

    def _clear_segment(self):
        # Keep up to the first two prediction windows, excluding trailing blanks.
        self.frames = deque(maxlen=FRAMES + self.STRIDE)
        self._start = None
        self._last_hand = None
        self.missing = 0
        self.since_prediction = 0
        self.candidate = None
        self._matches = 0

    def classify(self, frames) -> Prediction | None:
        if not len(frames):
            return None
        indices = np.linspace(0, len(frames) - 1, FRAMES).astype(int)
        sequence = np.stack([frames[i] for i in indices])
        coverage = np.any(sequence, axis=1).sum()
        if coverage < FRAMES * 0.65:
            self.status = f"Tracking gaps: {coverage}/{FRAMES} samples"
            return None
        result = self.model.predict(sequence)
        if not result or not result.prediction or result.prediction == "UNKNOWN":
            self.status = "Unrecognized motion"
            return None
        if result.confidence < self.threshold:
            self.status = f"Low score: {result.confidence:.1%} < {self.threshold:.0%}"
            return None
        self.status = "Checking consistency"
        return result

    def _finish_short_sign(self) -> Prediction | None:
        # Shorter gestures end before two full 32-sample windows are available.
        if len(self.frames) >= FRAMES + self.STRIDE:
            return None
        if len(self.frames) < 8:
            self.status = "Too few hand samples"
            return None
        if self._last_hand - self._start < self.MIN_SECONDS:
            self.status = "Sign too short"
            return None
        segment = list(self.frames)
        result = self.classify(segment)
        if not result:
            return None
        if result.prediction == self.spoken:
            self.status = "Repeat blocked: rest 1 second"
            return None
        earlier = self.classify(segment[:-2])
        if earlier and earlier.prediction == result.prediction:
            self.status = "Sign accepted"
            return result
        if earlier:
            self.status = "Conflicting predictions"
        return None

    def _pause(self, now, release):
        if self._quiet_since is None:
            self._quiet_since = self._previous if self._previous is not None else now
        self.missing += 1
        result = None
        if self.frames and now - self._last_hand >= self.END_SECONDS:
            result = self._finish_short_sign()
            if result:
                self.spoken = result.prediction
            self._clear_segment()
        if now - self._quiet_since >= release:
            self.spoken = None
        return result

    def push(self, frame: np.ndarray, timestamp: float | None = None) -> Prediction | None:
        """Consume a sample at its capture time in seconds.

        Untimed callers retain the 16 Hz, eight-blank-frame release convention.
        With timestamps, finish the gesture after half a second of observed
        silence, and re-arm the same label only after a full second of rest.
        """
        if timestamp is None:
            now = 0.0 if self._previous is None else self._previous + 1 / self.SAMPLE_RATE
            release = self.END_SECONDS
        else:
            if not math.isfinite(timestamp):
                raise ValueError("Capture timestamp must be finite")
            now = timestamp
            release = self.REPEAT_SECONDS
        if self._previous is not None:
            delta = now - self._previous
            if delta == 0:
                return None
            if delta < 0 or delta > self.END_SECONDS:
                # A video stall is not evidence that the signer lowered their hands.
                self.status = "Video gap: tracking reset"
                self._clear_segment()
                self._quiet_since = None
                self._previous = None

        if not frame.any():
            result = self._pause(now, release)
            self._previous = now
            return result
        self._previous = now

        if not self.frames:
            self._start = now
        elif not self.missing:
            # A single stray detection during a pause must not cancel it.
            self._quiet_since = None
        if self.missing:
            # Preserve actual missing observations for the coverage check.
            if self.frames:
                self.frames.extend([np.zeros_like(frame)] * min(self.missing, FRAMES))
            self.missing = 0
        self.frames.append(frame)
        self._last_hand = now
        self.since_prediction += 1
        if len(self.frames) < FRAMES:
            self.status = f"Collecting motion: {len(self.frames)}/{FRAMES}"
        if (len(self.frames) < FRAMES or self.since_prediction < self.STRIDE
                or now - self._start < self.MIN_SECONDS):
            return None
        self.since_prediction = 0
        result = self.classify(list(self.frames)[-FRAMES:])
        label = result.prediction if result else None
        self._matches = self._matches + 1 if label == self.candidate else 1
        self.candidate = label
        # During continuous tracking, tolerate two overlapping windows of
        # disagreement before switching away from an already spoken word.
        required = 3 if self.spoken else 2
        if result and label == self.spoken:
            self.status = "Repeat blocked: rest 1 second"
        elif result:
            self.status = f"Confirming sign: {self._matches}/{required}"
        if result and label != self.spoken and self._matches >= required:
            self.status = "Sign accepted"
            self.spoken = label
            return result
        return None
