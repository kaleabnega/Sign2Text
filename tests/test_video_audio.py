from contextlib import nullcontext
import wave
from threading import Event
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from sign2text import audio, video
from sign2text.landmarks import detector


def test_record_decode_and_release(tmp_path):
    path = tmp_path / "record.mp4"
    stop = Event()
    seen = []
    source = tmp_path / "source.mp4"
    writer = video.recorder(source, 20, (320, 240))
    for _ in range(10):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    with pytest.raises(RuntimeError, match="ended"):
        video.read_frames(str(source), path, stop, seen.append)
    assert len(seen) == 10
    with detector() as extract:
        frames = video.clip_features(path, extract)
    assert len(frames) == 10 and not np.any(frames)
    with pytest.raises(FileExistsError):
        video.recorder(path, 20, (320, 240))
    with video.capture(str(path)) as cam:
        assert cam.get(cv2.CAP_PROP_FPS) == 20


def test_route_is_explicit(monkeypatch, tmp_path):
    speakers = {"bluez_output.example": "M02S_FBF8", "internal": "Laptop"}
    monkeypatch.setattr(audio, "outputs", lambda: speakers)
    run = Mock()
    monkeypatch.setattr(audio, "run", run)
    sink = audio.resolve_output("M02S_FBF8")
    audio.play(sink, tmp_path / "test.wav")
    assert run.call_args.args[:3] == ("pw-play", "--target", "bluez_output.example")
    del speakers[sink]
    with pytest.raises(RuntimeError, match="disconnected"):
        audio.play(sink, tmp_path / "test.wav")
    run.assert_called_once()
    with pytest.raises(RuntimeError):
        audio.resolve_output("M02S_FBF8")


def test_offline_speech(tmp_path):
    wav = tmp_path / "label.wav"
    audio.synthesize("YOUNG WOMAN", wav)
    with wave.open(str(wav)) as sound:
        assert sound.getframerate() == 48000
        assert sound.getnframes() > 1000
    with pytest.raises(ValueError):
        audio.synthesize("unexpected:filter", wav)


def test_usb_decoder():
    import subprocess
    from sign2text import android

    # Use a paced H.264 stream in place of Android's screenrecord process.
    source = subprocess.Popen([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-re", "-f", "lavfi", "-i",
        "color=red:size=320x240:rate=20", "-t", "1.5", "-c:v", "libx264", "-tune",
        "zerolatency", "-f", "h264", "-",
    ], stdout=subprocess.PIPE)
    try:
        with android.decode(source.stdout) as stream:
            image = android.read_image(stream)
            assert image.shape == (600, 800, 3)
            assert image[300, 400, 2] > 200
    finally:
        android.stop(source)
        source.stdout.close()


def test_usb_bridge_owns_only_its_forward(monkeypatch):
    from sign2text import android

    monkeypatch.setattr(android.shutil, "which", lambda name: "/usr/bin/adb")
    adb = Mock(side_effect=[Mock(returncode=0, stdout="43210\n"), Mock(returncode=0)])
    monkeypatch.setattr(android.subprocess, "run", adb)
    with pytest.raises(RuntimeError, match="camera"):
        with android.bridge() as url:
            assert url == "rtsp://127.0.0.1:43210/ch0"
            raise RuntimeError("camera disconnected")
    assert [c.args[0] for c in adb.call_args_list] == [
        ["adb", "-d", "forward", "tcp:0", "localabstract:org.sign2text.bridge.rtsp"],
        ["adb", "-d", "forward", "--remove", "tcp:43210"],
    ]


def test_unavailable_phone_never_opens_a_camera(monkeypatch):
    from sign2text import android

    monkeypatch.setattr(android.shutil, "which", lambda name: "/usr/bin/adb")
    adb = Mock(return_value=Mock(returncode=1, stdout="", stderr="no devices"))
    monkeypatch.setattr(android.subprocess, "run", adb)
    with pytest.raises(RuntimeError, match="no devices"):
        with android.bridge():
            pytest.fail("no phone")
    adb.assert_called_once()


def test_selected_clip_transfer():
    from io import BytesIO
    from sign2text.android import receive_clip

    result = BytesIO()
    receive_clip(BytesIO(b"\0\0\0\x03abc\0\0\0\x02de\0\0\0\0"), result)
    assert result.getvalue() == b"abcde"


@pytest.mark.parametrize("data", [b"", b"\0\0\0\0", b"\0\0\0\x06abc", b"\0\x01\0\x01"])
def test_reject_invalid_phone_clip(data):
    from io import BytesIO
    from sign2text.android import receive_clip

    with pytest.raises(RuntimeError):
        receive_clip(BytesIO(data), BytesIO())


def test_two_signs_in_one_clip(tmp_path):
    source = tmp_path / "two.mp4"
    writer = video.recorder(source, 20, (64, 64))
    try:
        for value in [70] * 15 + [0] * 10 + [200] * 20 + [0] * 10 + [70] * 9:
            writer.write(np.full((64, 64, 3), value, np.uint8))
    finally:
        writer.release()

    def extract(image):
        return np.array([round(image.mean() / 70)])

    last = video.clip_features(source, extract, last_sign=True)
    selected = video.clip_features(source, extract, start_at=1.25, end_at=2.25)
    assert len(last) == len(selected) == 20
    assert np.all(np.stack(last) == 3)
    np.testing.assert_array_equal(last, selected)
    with pytest.raises(ValueError, match="eight"):
        video.clip_features(source, extract, start_at=3)


def test_short_dropout_does_not_split_a_sign():
    frames = np.array([[0], [1], [0], [0], [1], [0], [0], [0], [0], [0], [1]])
    assert list(video.hand_intervals(frames, 10)) == [(1, 5), (10, 11)]
    assert not list(video.hand_intervals(np.zeros((30, 126)), 10))


def test_last_sign_skips_brief_trailing_detection():
    # Reproduce the detection timing with synthetic data, without retaining video.
    frames = np.zeros((221, 1))
    for start, stop in [(5, 27), (64, 84), (136, 178), (208, 221)]:
        frames[start:stop] = 1
    assert video.last_sign_interval(frames, 30.1295) == (136, 178)
    with pytest.raises(ValueError, match="half a second"):
        video.last_sign_interval(frames[178:], 30.1295)


def test_rtsp_tunnels_video_over_tcp(monkeypatch):
    import av

    camera = Mock()
    camera.streams.video = [Mock(average_rate=30)]
    frame = Mock()
    partial = Mock(is_keyframe=False)
    invalid = Mock(is_keyframe=True)
    invalid.decode.side_effect = av.error.InvalidDataError(1, "missing parameter sets")
    valid = Mock(is_keyframe=True)
    valid.decode.return_value = [frame]
    camera.demux.return_value = [partial, invalid, valid]
    connect = Mock(return_value=nullcontext(camera))
    monkeypatch.setattr(av, "open", connect)
    stop = Event()
    received = []

    def publish(item):
        received.append(item[1])
        stop.set()

    video.read_frames("rtsp://127.0.0.1:43210/ch0", None, stop, publish)
    options = connect.call_args.kwargs["options"]
    assert options["rtsp_transport"] == "tcp"
    assert options["allowed_media_types"] == "video"
    partial.decode.assert_not_called()
    invalid.decode.assert_called_once()
    assert received == [frame.to_ndarray.return_value]
    frame.to_ndarray.assert_called_once_with(format="bgr24")


def test_phone_audio_waits_for_glasses_ack(monkeypatch):
    import socket
    from sign2text import android

    sock = Mock()
    sock.recv.side_effect = [b"\x01", b"\x01"]
    monkeypatch.setattr(android, "forward", lambda channel: nullcontext(12345))
    monkeypatch.setattr(socket, "create_connection", lambda addr, timeout: nullcontext(sock))
    with audio.speech(None, phone=True) as speak:
        speak("DOCTOR")
    packet, = sock.sendall.call_args.args
    assert int.from_bytes(packet[:4], "big") == len(packet) - 4 > 1000
    assert packet[4:8] != b"RIFF"
    assert sock.recv.call_count == 2
    monkeypatch.setattr(audio, "sleep", lambda _: None)
    sock.recv.side_effect = [b"", ConnectionResetError(), b"\x01"]
    with audio.phone_output():
        pass
    monkeypatch.setattr(audio, "monotonic", Mock(side_effect=[0, 61]))
    sock.recv.side_effect = [b""]
    with pytest.raises(RuntimeError, match="Phone audio unavailable"):
        with audio.speech(None, phone=True):
            pytest.fail("Audio should require a connected glasses route")
