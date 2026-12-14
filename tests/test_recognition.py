from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from sign2text.api import app, model
from sign2text.landmarks import features
from sign2text.model import CACHE, FEATURES, FRAMES, Prediction
from sign2text.recognition import Recognizer


torch.set_num_threads(1)
X = np.load(CACHE / "val_sequences.npy")
Y = np.load(CACHE / "val_labels.npy")


def test_checkpoint_and_label_order():
    actual = [model.predict(x) for x in X]
    assert sum(p.prediction == model.labels[y] for p, y in zip(actual, Y)) >= 76
    assert all(sum(p.scores) == pytest.approx(1.0) for p in actual)


def test_api():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    answer = client.post("/predict", json={"sequence": X[0].tolist()})
    assert answer.json()["prediction"] == model.predict(X[0]).prediction
    for invalid in ([], [[0] * FEATURES] * FRAMES, X[1].tolist()[:-1] + [[1, 2]]):
        assert client.post("/predict", json={"sequence": invalid}).status_code == 422


def test_shape_and_finiteness():
    with pytest.raises(ValueError):
        model.predict(np.full((FRAMES, FEATURES), np.nan))


def test_landmarks_preserve_training_convention():
    points = Obj(landmark=[Obj(x=n, y=2 * n, z=1) for n in range(21)])
    side = Obj(classification=[Obj(label="Right")])
    frame = features(Obj(multi_hand_landmarks=[points], multi_handedness=[side]))
    left, right = frame.reshape(2, 21, 3)
    assert not left.any()
    np.testing.assert_allclose(right.mean(axis=0), 0, atol=1e-7)
    assert np.linalg.norm(right) == pytest.approx(1)
    assert right[0, 0] < 0 < right[-1, 0]


def test_stability_silence_and_release():
    fake = Mock()
    happy = Prediction("HAPPY", 0.98, [])
    sad = Prediction("SAD", 0.99, [])
    fake.predict.return_value = happy
    gate = Recognizer(fake)

    def feed(n, hand=True):
        vector = np.full(FEATURES, float(hand), dtype=np.float32)
        return [p for _ in range(n) if (p := gate.push(vector))]

    assert feed(60, False) == []
    fake.predict.assert_not_called()
    assert feed(32) == []
    fake.predict.return_value = Prediction("HAPPY", 0.5, [])
    assert feed(4) == []
    fake.predict.return_value = happy
    assert feed(4) == []
    assert feed(80) == [happy]
    fake.predict.return_value = sad
    assert feed(12) == [sad]
    assert feed(8, False) == []
    assert feed(36) == [sad]


def test_clip_resampling():
    fake = Mock()
    fake.predict.return_value = Prediction("GOD", 1.0, [])
    gate = Recognizer(fake)
    assert gate.classify(np.zeros((50, FEATURES))) is None
    fake.predict.assert_not_called()
    gate.classify(np.arange(1, 51)[:, None])
    np.testing.assert_array_equal(fake.predict.call_args.args[0].ravel(),
                                  np.linspace(1, 50, 32).astype(int))


def test_live_short_doctor_at_end_of_pause():
    # Simulate a 1.4 s isolated sign at 16 samples/s from held-out landmarks.
    gate = Recognizer(model)
    clip = X[np.flatnonzero(Y == model.labels.index("DOCTOR"))[0]]
    part = clip[np.linspace(0, 31, 22).astype(int)]
    blank = np.zeros(FEATURES)
    assert all(gate.push(frame) is None for frame in part)
    assert all(gate.push(blank) is None for _ in range(7))
    assert gate.push(blank).prediction == "DOCTOR"
    assert all(gate.push(blank) is None for _ in range(20))


def test_brief_and_disagreeing_short_signs_stay_silent():
    fake = Mock()
    gate = Recognizer(fake)
    hand = np.ones(FEATURES)
    pause = [np.zeros(FEATURES)] * 8
    assert all(gate.push(frame) is None for frame in [hand] * 13 + pause)
    fake.predict.assert_not_called()
    fake.predict.side_effect = [Prediction("HAPPY", 0.99, []), Prediction("SAD", 0.97, [])]
    assert all(gate.push(frame) is None for frame in [hand] * 22 + pause)
    assert fake.predict.call_count == 2


def live_input(rate=16):
    """Feed a deterministic stream and collect only the announcements."""
    fake = Mock()
    gate = Recognizer(fake)
    tick = 0

    def feed(samples, word="DOCTOR", skip=0):
        nonlocal tick
        tick += skip
        if word is not None:
            fake.predict.return_value = Prediction(word, 0.99, [])
        features = np.full(FEATURES, float(word is not None), dtype=np.float32)
        announcements = []
        for _ in range(samples):
            result = gate.push(features, timestamp=tick / rate)
            tick += 1
            if result:
                announcements.append(result.prediction)
        return announcements

    return feed


@pytest.mark.parametrize("rate", [10, 16, 24])
def test_repeat_needs_observed_rest_at_variable_rates(rate):
    feed = live_input(rate)
    assert feed(48) == ["DOCTOR"]
    assert feed(rate - 1, None) == []
    assert feed(48) == []
    assert feed(rate, None) == []
    assert feed(48) == ["DOCTOR"]


def test_stray_detection_during_pause_does_not_retrigger():
    feed = live_input()
    assert feed(36) == ["DOCTOR"]
    assert feed(7, None) + feed(1) + feed(7, None) == []
    assert feed(36) == []
    # A longer rest is deliberate even with one stray detection in the middle.
    assert feed(8, None) + feed(1) + feed(8, None) == []
    assert feed(36) == ["DOCTOR"]


def test_label_transition_requires_stable_evidence():
    feed = live_input()
    assert feed(36) == ["DOCTOR"]
    assert feed(8, "ENGINEER") + feed(16) == []
    assert feed(12, "ENGINEER") == ["ENGINEER"]
    assert feed(12, "DOCTOR") == ["DOCTOR"]


def test_capture_stall_clears_windows_but_cannot_rearm_speech():
    feed = live_input()
    assert feed(32) == []
    assert feed(4, skip=16) == []
    assert feed(32) == ["DOCTOR"]
    assert feed(40, skip=32) == []
    assert feed(16, None) == []
    assert feed(36) == ["DOCTOR"]


def test_short_sign_with_slow_sampling_uses_elapsed_time():
    feed = live_input(10)
    assert feed(11) == []
    assert feed(5, None) == ["DOCTOR"]
    assert feed(11) + feed(5, None) == []
    assert feed(5, None) + feed(11) == []
    assert feed(5, None) == ["DOCTOR"]


def test_repeated_or_invalid_timestamps_cannot_create_a_match():
    fake = Mock()
    gate = Recognizer(fake)
    hand = np.ones(FEATURES)
    for _ in range(64):
        assert gate.push(hand, timestamp=1) is None
    fake.predict.assert_not_called()
    with pytest.raises(ValueError, match="timestamp"):
        gate.push(hand, timestamp=float("nan"))


@pytest.mark.parametrize("rejected", [None, Prediction("UNKNOWN", 1, [])])
def test_rejected_class_never_announced(rejected):
    fake = Mock()
    fake.predict.return_value = rejected
    gate = Recognizer(fake)
    hand = np.ones(FEATURES)
    assert gate.classify([hand] * FRAMES) is None
    assert all(gate.push(hand, timestamp=t / 16) is None for t in range(64))


def test_released_live_model_keeps_label_order_and_unknown():
    from sign2text.__main__ import LIVE_MODEL
    from training.candidate import Candidate

    live = Candidate(LIVE_MODEL)
    assert live.labels == model.labels + ["UNKNOWN"]
    assert not live.holistic
    predictions = [Recognizer(live).classify(x) for x in X]
    assert sum(p is not None and p.prediction == model.labels[i]
               for p, i in zip(predictions, Y)) >= 76


def test_preview_explains_silent_windows_and_repeats():
    fake = Mock()
    gate = Recognizer(fake)
    ones = np.ones(FEATURES)
    fake.predict.return_value = Prediction("DOCTOR", .62, [])
    for _ in range(32):
        assert gate.push(ones) is None
    assert "Low score" in gate.status
    fake.predict.return_value = Prediction("DOCTOR", .98, [])
    for _ in range(8):
        event = gate.push(ones)
    assert event and gate.status == "Sign accepted"
    for _ in range(4):
        assert gate.push(ones) is None
    assert "Repeat blocked" in gate.status
    assert gate.classify(np.zeros((32, FEATURES))) is None
    assert "Tracking gaps" in gate.status
