from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np

from sign2text.graphics import Preview, project
from sign2text.landmarks import _LiveDetector, features


def test_project_is_translation_and_scale_invariant_and_rotates_depth():
    hand = np.array([[-1., 0, 0], [1., 0, 0]])
    assert np.allclose(project(hand, 0, 0, 100)[:, 0], [-100, 100])
    rotated = project(hand*7 + 4, 90, 0, 100)
    assert np.allclose(rotated, [[0, 0, 1], [0, 0, -1]])
    assert np.isfinite(project(hand*0, 0, 0, 100)).all()


def test_crop_to_source_coordinates_leave_classifier_unchanged():
    faces, hands = Mock(), Mock()
    faces.process.return_value = Obj(detections=[])
    results = Obj(multi_hand_landmarks=[Obj(landmark=[
        Obj(x=i/40, y=.5, z=-.1) for i in range(21)])],
        multi_handedness=[Obj(classification=[Obj(label="Right")])])
    hands.process.return_value = results
    detector = _LiveDetector(faces, hands)
    frame = np.zeros((480, 640, 3), np.uint8)
    detector(frame)
    detector.box = (50, 100, 200)
    assert np.array_equal(detector(frame), features(results))
    assert np.allclose(detector.geometry[0][-1], [150, 200, -20])
    detector.reset()
    assert not detector.geometry


def test_trails_match_reordered_hands_and_clear_after_loss():
    preview = Preview()
    a = np.zeros((21, 3))
    b = a + 200
    preview.track([a, b], 0, (480, 640))
    assert preview.track([b, a], .1, (480, 640))[0] is a
    assert len(preview.paths[0]) == 2
    preview.track([a], .2, (480, 640))
    assert not preview.paths[1]
    preview.track([a], 1, (480, 640))
    assert len(preview.paths[0]) == 1


def test_preview_controls_and_source_privacy():
    preview = Preview()
    source = np.zeros((360, 640, 3), np.uint8)
    hands = [np.arange(63).reshape(21, 3)*3 + 50]
    view = preview.render(source, hands, 0, Obj(prediction="THANK GOD", confidence=.97), 20)
    assert view.shape == (720, 1200, 3)
    assert not source.any()
    assert preview.key(ord('d'))
    assert preview.yaw == 30
    for key in 'rth':
        assert preview.key(ord(key))
    assert preview.yaw == 25 and not preview.trails and not preview.overlay
    assert not preview.key(ord('q'))
