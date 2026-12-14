"""Regression tests use generated examples, no camera or external dataset."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from sign2text.model import FRAMES, Prediction
from training import evaluate, extract, train
from training.candidate import Candidate, HANDS, UNKNOWN
from training.extract import DIM, HAND_DIM, SCHEMA


def test_holistic_features_keep_hand_gate_and_normalize_position():
    def landmarks(n):
        return SimpleNamespace(landmark=[
            SimpleNamespace(x=i / 30, y=i / 40, z=-i / 60) for i in range(n)
        ])

    result = SimpleNamespace(left_hand_landmarks=None, right_hand_landmarks=None,
                             pose_landmarks=landmarks(33), face_landmarks=landmarks(468))
    assert not extract.features(result).any()
    result.left_hand_landmarks = landmarks(21)
    initial = extract.features(result)
    assert initial.shape == (DIM,)
    assert np.linalg.norm(initial[:63]) == pytest.approx(1)
    assert not initial[63:HAND_DIM].any()
    assert initial[HAND_DIM:HAND_DIM + 14].any()
    assert initial[HAND_DIM + 14:].any()
    for part in (result.left_hand_landmarks, result.pose_landmarks, result.face_landmarks):
        for point in part.landmark:
            point.x += 0.05
            point.y += 0.03
    np.testing.assert_allclose(initial, extract.features(result), atol=1e-5)


def test_clip_sampling_uses_capture_fps_and_releases_decoder(monkeypatch):
    cam = Mock()
    cam.get.return_value = 30
    cam.grab.side_effect = [True] * 30 + [False]
    cam.retrieve.side_effect = lambda: (True, np.array([cam.grab.call_count - 1]))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: cam)
    sequence = extract.sample_clip("clip.mp4", lambda frame: frame)
    np.testing.assert_array_equal(sequence[:, 0], np.ceil(np.arange(16) * 30 / 16))
    cam.release.assert_called_once()


def test_held_out_split_keeps_tracker_failures_and_rejects_duplicate_clips(tmp_path):
    labels = ["DOCTOR", UNKNOWN]
    for signer in ("01", "02", "03"):
        for i, label in enumerate(labels):
            folder = tmp_path / signer / label
            folder.mkdir(parents=True)
            value = 0 if signer == "03" and i == 1 else int(signer)
            np.save(folder / f"{SCHEMA}-{signer}-{i}.npy", np.full((7, DIM), value))
    (x, _), (test, truth) = train.split_features(tmp_path, labels, "03")
    assert x.shape == (4, FRAMES, DIM)
    assert set(np.unique(x)) == {1, 2}
    assert test.shape == (2, FRAMES, DIM)
    assert truth.tolist() == [0, 1]
    assert np.all(test[0] == 3) and not test[1].any()
    np.save(tmp_path / "03" / "DOCTOR" / f"{SCHEMA}-01-0.npy", np.ones((3, DIM)))
    with pytest.raises(ValueError, match="Duplicate recording"):
        train.split_features(tmp_path, labels, "03")


@pytest.mark.parametrize(("schema", "dim"), [(HANDS, HAND_DIM), (SCHEMA, DIM)])
def test_training_roundtrip_without_filling_missing_hands(tmp_path, schema, dim):
    labels = ["DOCTOR", UNKNOWN]
    x = np.zeros((5, FRAMES, dim), dtype=np.float32)
    x[:4, :, :63] = 0.1
    x[:, :, HAND_DIM:] = 0.2
    y = np.array([0, 1, 1, 0, 0])
    assert not train.augment(torch.from_numpy(x))[:, :, 63:HAND_DIM].any()
    with torch.random.fork_rng(devices=[]):
        net, used = train.fit((x, y), labels, epochs=1, seed=7)
    assert used == 4
    path = tmp_path / "model.pt"
    torch.save(dict(schema=schema, labels=labels, weights=net.state_dict()), path)
    model = Candidate(path)
    assert model.holistic == (schema == SCHEMA)
    result = model.predict(x[0])
    assert result.prediction in labels
    assert sum(result.scores) == pytest.approx(1)
    with pytest.raises(ValueError, match="No hands"):
        model.predict(x[-1])
    with pytest.raises(ValueError, match="Expected"):
        model.predict(x[0, 1:])


def test_unknown_and_low_confidence_are_not_announced():
    model = Mock()
    model.predict.side_effect = [
        Prediction("DOCTOR", 0.9, []), Prediction("ENGINEER", 0.89, []),
        Prediction(UNKNOWN, 1.0, []), Prediction("ENGINEER", 0.99, []),
        Prediction("DOCTOR", 0.97, []),
    ]
    x = np.ones((6, FRAMES, HAND_DIM))
    x[-1, :12] = 0
    data = x, np.array([0, 0, 2, 2, 1, 0])
    stats = train.evaluate(model, data, ["DOCTOR", "ENGINEER", UNKNOWN])
    assert stats["known"] == 4
    assert stats["correct"] == 1 and stats["wrong"] == 1 and stats["missed"] == 2
    assert stats["unknown"] == 2 and stats["false_accept"] == 1
    assert model.predict.call_count == 5


def test_comparison_uses_fresh_detector_per_recording_and_shared_inputs(tmp_path, monkeypatch):
    contexts = []

    @contextmanager
    def detector():
        state = object()
        contexts.append(state)
        yield state

    def sample(path, observe):
        assert contexts[-1] is observe
        return np.full((13, HAND_DIM), len(contexts), dtype=np.float32)

    monkeypatch.setattr(evaluate, "detector", detector)
    monkeypatch.setattr(evaluate, "sample_clip", sample)
    for label in ("DOCTOR", UNKNOWN):
        (tmp_path / label).mkdir()
        (tmp_path / label / "clip.mp4").touch()
    models = [Mock(holistic=False, labels=["DOCTOR"]) for _ in range(2)]
    for model in models:
        model.predict.return_value = Prediction("DOCTOR", 1, [])
    result = evaluate.compare(tmp_path, *models)
    assert result["recordings"] == len(contexts) == 2
    assert result["candidate"] == result["bundled"]
    np.testing.assert_array_equal(
        [call.args[0] for call in models[0].predict.call_args_list],
        [call.args[0] for call in models[1].predict.call_args_list],
    )


def test_camera_view_is_consistent_within_a_clip():
    image = np.full((256, 256, 3), 145, np.uint8)
    apply = extract.camera_view(3)
    output = apply(image)
    assert output.shape == (640, 960, 3)
    np.testing.assert_array_equal(output, apply(image))
    np.testing.assert_array_equal(output, extract.camera_view(3)(image))
    assert not np.array_equal(output, extract.camera_view(4)(image))


def test_feature_cache_keeps_hands_and_holistic_separate(tmp_path):
    folder = tmp_path / "videos" / "01" / "DOCTOR"
    folder.mkdir(parents=True)
    (folder / "a.mp4").write_bytes(b"example")
    _, original = next(extract.jobs(tmp_path / "videos", tmp_path / "features"))
    original.parent.mkdir(parents=True)
    original.touch()
    assert not list(extract.jobs(tmp_path / "videos", tmp_path / "features"))
    _, camera = next(extract.jobs(tmp_path / "videos", tmp_path / "features", extract.CAMERA))
    assert camera != original
