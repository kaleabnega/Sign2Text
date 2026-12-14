from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from sign2text.landmarks import _LiveDetector, _signer_box


def face(x=0.5, y=0.25, width=0.06):
    box = Obj(xmin=x - width / 2, ymin=y - width / 2, width=width, height=width)
    return Obj(location_data=Obj(relative_bounding_box=box))


@pytest.mark.parametrize("x,y", [(0, 0), (1, 1), (0, 1), (1, 0), (0.5, 0.5)])
def test_live_crop_fits_image_edges(x, y):
    left, top, side = _signer_box((1200, 1600), face(x, y))
    assert 0 <= left <= left + side <= 1600
    assert 0 <= top <= top + side <= 1200
    assert 0 < side < 1200
    assert left <= x * 1600 <= left + side
    assert top <= y * 1200 <= top + side


def test_live_crop_survives_brief_occlusion_but_does_not_invent_hands():
    faces, hands = Mock(), Mock()
    faces.process.side_effect = [
        Obj(detections=[face(width=0.03), face()]),
        Obj(detections=None),
        Obj(detections=None),
    ]
    hands.process.return_value = Obj(multi_hand_landmarks=None, multi_handedness=None)
    detect = _LiveDetector(faces, hands)
    image = np.zeros((1200, 1600, 3), np.uint8)
    image[:, :, 0] = 100
    for _ in range(12):
        result = detect(image)
        assert result.shape == (126,) and result.dtype == np.float32
        assert not result.any()
        assert hands.process.call_args.args[0].shape == (528, 528, 3)
    assert faces.process.call_count == 2
    detect(image)
    rgb = hands.process.call_args.args[0]
    assert rgb.shape == (480, 640, 3)
    assert rgb[0, 0].tolist() == [0, 0, 100]


def test_stream_reset_and_new_resolution_discard_the_old_crop():
    faces, hands = Mock(), Mock()
    hands.process.return_value = Obj(multi_hand_landmarks=None, multi_handedness=None)
    faces.process.return_value = Obj(detections=[face()])
    detect = _LiveDetector(faces, hands)
    frame = np.zeros((1200, 1600, 3), np.uint8)
    detect(frame)
    detect.reset()
    faces.process.return_value = Obj(detections=[])
    detect(frame)
    hands.reset.assert_called_once()
    assert hands.process.call_args.args[0].shape == (480, 640, 3)
    detect(frame[:256, :256])
    assert hands.reset.call_count == 2
    assert hands.process.call_args.args[0].shape == (256, 256, 3)
