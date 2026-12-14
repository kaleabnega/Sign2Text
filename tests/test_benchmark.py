"""Check the same scoring logic used for simulated and glasses playbacks."""

import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from sign2text import __main__ as cli
from sign2text import benchmark as bench
from sign2text.model import Prediction


def schedule():
    a = np.full((4, 4, 3), 71, dtype=np.uint8)
    b = np.full_like(a, 225)
    return bench.Benchmark([
        bench.Trial("DOCTOR", 3, 4, [a]*15),
        bench.Trial("ENGINEER", 6, 7, [b]*15),
    ])


def test_playback_includes_final_release_and_no_label_input(tmp_path):
    test = schedule()
    seen = []
    def detect(frame):
        # Simulated camera crop with a blank between the two distinct inputs.
        seen.append(int(frame[600, 900, 0]))
        return np.array([seen[-1] != 18])

    gate = Mock()
    gate.push.return_value = None
    path = tmp_path / "score.json"
    result = bench.replay(test, gate, detect, path, sample_rate=10)
    assert result["exact"] == 0
    assert result["hands"] == result["samples"] == 20
    assert seen == [18]*30 + [71]*10 + [18]*20 + [225]*10 + [18]*20
    assert gate.push.call_count == 90
    for tick, call in enumerate(gate.push.call_args_list):
        assert len(call.args) == 1
        assert call.kwargs == {"timestamp": pytest.approx(tick/10)}
    assert json.loads(path.read_text()) == result


def test_release_decisions_duplicates_misses_and_wrong_labels(tmp_path):
    test = schedule()
    def emit(t, label):
        test.observe(np.float64(t), np.ones(1), Prediction(label, 0.99, []), np.float64(t))

    emit(1, "GOD")
    emit(4.5, "DOCTOR")
    emit(6.1, "ENGINEER")
    emit(6.2, "ENGINEER")
    emit(7.5, "HAPPY")
    path = tmp_path / "report.json"
    report = test.report("unit", path)
    assert json.loads(path.read_text()) == report
    assert (report["exact"], report["outside"], report["duplicates"]) == (1, 1, 1)
    assert report["trials"][0]["decision_after_end_s"] == 0.5
    assert report["trials"][1]["decision_after_end_s"] == -0.9
    with pytest.raises(FileExistsError):
        test.report("unit", path)


@pytest.mark.parametrize("flags", [
    ["--benchmark", "--phone-audio"], ["--benchmark", "--speaker", "Bluetooth"],
    ["--benchmark", "--live-test"], ["--bridge", "--mute", "--live-test", "--record", "bad.mp4"],
    ["--bridge", "--mute", "--report", "score.json"],
    ["--bridge", "--live-test", "--mute", "--seconds", "1"],
])
def test_invalid_benchmark_combination_rejected_before_opening_hardware(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["sign2text", *flags])
    with pytest.raises(SystemExit):
        cli.arguments()


def test_reference_clip_checksum_failure(tmp_path):
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "doctor.mp4").write_bytes(b"bad bytes")
    (tmp_path / "manifest.json").write_text('[{"file":"doctor.mp4","sha256":"bad"}]')
    with pytest.raises(ValueError, match="contents"):
        bench.load_trials(tmp_path)


def test_live_benchmark_shows_all_stimuli_and_stops(monkeypatch):
    test = schedule()
    clock = iter([100.0, *(100.0 + tick / 4 for tick in range(37))])
    monkeypatch.setattr(bench.time, "monotonic", lambda: next(clock))
    shown = []
    for operation in ("namedWindow", "setWindowProperty", "waitKey", "getWindowProperty"):
        monkeypatch.setattr(bench.cv2, operation, Mock(return_value=1))
    monkeypatch.setattr(bench.cv2, "imshow", lambda window, frame: shown.append(frame[0, 600, 0]))
    display = bench.Display(test)
    assert all(display.show() for _ in range(36))
    assert not display.show()
    assert shown == [18]*13 + [71]*4 + [18]*8 + [225]*4 + [18]*8


def test_live_benchmark_waits_through_stalls_and_reports_completed_trials(monkeypatch, tmp_path):
    test = schedule()
    display = bench.Display(test)
    display.start = 100.
    display.previous = 106.
    test.elapsed = 6.
    monkeypatch.setattr(bench.time, "monotonic", lambda: 113.)
    for operation in ("imshow", "waitKey", "getWindowProperty"):
        monkeypatch.setattr(bench.cv2, operation, Mock(return_value=1))
    assert display.show()
    assert test.elapsed == 6.
    test.observe(4., np.ones(1), Prediction("DOCTOR", .98, []), 4.1)
    path = tmp_path / "partial.json"
    result = test.report("camera", path, partial=True)
    assert json.loads(path.read_text()) == result
    assert result["gaps"] == [{"at_s": 6., "duration_s": 7.}]
    assert result["planned"] == 2 and not result["complete"]
    assert len(result["trials"]) == result["exact"] == 1
