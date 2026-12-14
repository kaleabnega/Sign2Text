import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sign2text import __main__ as cli
from sign2text.model import CACHE, Classifier
from sign2text.recognition import Recognizer


def test_live_model_to_speaker(monkeypatch):
    """Replay real landmarks at camera cadence without opening a physical camera."""
    frames = np.load(CACHE / "val_sequences.npy")[0]
    model = Classifier()
    expected = model.predict(frames).prediction
    vector = iter([*frames, *([frames[-1]] * 5)])
    ticks = iter(n / 16 for n in range(38))

    @contextmanager
    def live(source, record):
        async def receive():
            return next(ticks), np.zeros((60, 80, 3), dtype=np.uint8)
        yield receive

    monkeypatch.setattr(cli.video, "live", live)
    speak = Mock()
    args = SimpleNamespace(record=None, seconds=37 / 16, preview=False)
    asyncio.run(cli.stream(0, args, Recognizer(model), lambda _: next(vector), speak))
    assert [call.args for call in speak.call_args_list if call.args] == [(expected,)]


def test_usb_session_records_and_replays_without_hands(tmp_path, monkeypatch):
    """Drive the real decoder, recorder, detector, CLI and teardown with a test display."""
    import os
    import subprocess
    import sys

    from sign2text.video import capture

    adb = tmp_path / "adb"
    adb.write_text("""#!/bin/sh
if [ "$2" = get-state ]; then
    echo device
    exit 0
fi
exec ffmpeg -nostdin -loglevel error -re -f lavfi -i color=black:size=320x240:rate=25 -t 7 -c:v libx264 -tune zerolatency -f h264 -
""")
    adb.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    target = tmp_path / "session.mp4"
    run = subprocess.run([sys.executable, "-m", "sign2text", "--android", "--mute", "--seconds", "2.5",
                          "--record", str(target)], capture_output=True, text=True, timeout=25)
    assert run.returncode == 0, run.stderr
    assert "Receiving 800x600" in run.stdout
    assert "%" not in run.stdout
    with capture(str(target)) as cam:
        assert cam.read()[0]
    replay = subprocess.run([sys.executable, "-m", "sign2text", "--clip", str(target), "--mute"],
                            capture_output=True, text=True, timeout=25)
    assert replay.returncode == 0, replay.stderr
    assert "No confident sign" in replay.stdout


def test_record_visible_dashboard_on_quit(tmp_path, monkeypatch):
    import av
    import pytest

    ticks = iter([50., 50.1, 50.35])

    @contextmanager
    def live(source, record):
        async def receive():
            return next(ticks), np.zeros((60, 80, 3), dtype=np.uint8)
        yield receive

    path = tmp_path / "demo.mp4"
    shown = []

    def show(self, image):
        shown.append(image)
        return len(shown) < 3

    monkeypatch.setattr(cli.video, "live", live)
    monkeypatch.setattr(cli.Preview, "show", show)
    args = SimpleNamespace(record=None, record_preview=path, seconds=None, preview=True)
    extract = Mock(return_value=np.zeros(126), geometry=[])
    asyncio.run(cli.stream(0, args, Recognizer(Mock()), extract, Mock()))
    with av.open(str(path)) as saved:
        assert not saved.streams.audio
        frames = list(saved.decode(video=0))
    assert [frame.time for frame in frames] == pytest.approx([0., .1, .35], abs=.001)
    for decoded, original in zip(frames, shown):
        pixels = decoded.to_ndarray(format="bgr24")
        assert pixels.shape == (720, 1200, 3)
        assert np.abs(pixels.astype(float) - original).mean() < 6
    with pytest.raises(FileExistsError), cli.video.preview_recording(path) as save:
        save(shown[0], 0)
