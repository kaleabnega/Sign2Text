"""Full-rate local recording and a bounded, latest-frame feed for inference."""

import asyncio
import math
import time
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

import cv2

from . import android


@contextmanager
def capture(source):
    if isinstance(source, str) and "://" in source:
        cam = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
        ])
    else:
        cam = cv2.VideoCapture(source)
    try:
        if not cam.isOpened():
            raise RuntimeError("Cannot open video. Check the camera path or stream and permissions.")
        yield cam
    finally:
        cam.release()


def recorder(path: Path, fps: float, size: tuple[int, int]):
    if path.suffix.lower() != ".mp4":
        raise ValueError("Recording needs an .mp4 filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False, mode=0o600)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot initialize MP4 recording at {path}")
    return writer


def read_frames(source, record, stop, publish):
    if source == "android":
        with android.display() as pipe:
            write_frames(lambda: android.read_image(pipe), android.FPS, record, stop, publish)
        return

    if isinstance(source, str) and source.startswith("rtsp://"):
        import av

        # ADB carries only the RTSP TCP connection. Request the video track
        # alone and avoid the default multi-second stream analysis buffer.
        options = {"rtsp_transport": "tcp", "allowed_media_types": "video",
                   "probesize": "131072", "analyzeduration": "250000"}
        try:
            with av.open(source, options=options, timeout=(9, 10)) as cam:
                if not cam.streams.video:
                    raise RuntimeError("RTSP server did not offer a video track.")
                fps = float(cam.streams.video[0].average_rate or 30)
                def decoded():
                    # Joining mid-GOP can deliver slices before the first
                    # H.264 parameter sets. Keep the same RTSP session open.
                    waiting = True
                    deadline = time.monotonic() + 10
                    for packet in cam.demux(video=0):
                        if stop.is_set():
                            return
                        if time.monotonic() > deadline:
                            raise RuntimeError("RTSP camera sent no decodable video for ten seconds.")
                        if waiting and not packet.is_keyframe:
                            continue
                        try:
                            for frame in packet.decode():
                                deadline = time.monotonic() + 10
                                yield frame
                            waiting = False
                        except av.error.InvalidDataError:
                            waiting = True

                frames = decoded()

                def read_rtsp():
                    frame = next(frames, None)
                    if frame is None:
                        raise RuntimeError("RTSP camera stream ended.")
                    return frame.to_ndarray(format="bgr24")

                write_frames(read_rtsp, fps if 1 <= fps <= 120 else 30, record, stop, publish)
        except av.error.FFmpegError as exc:
            raise RuntimeError("RTSP video unavailable. Restart preview and wait for Ready for USB "
                               "when using the bridge, or check the camera URL.") from exc
        return

    with capture(source) as cam:
        def read():
            ok, frame = cam.read()
            if not ok:
                raise RuntimeError("Video stream ended or disconnected")
            return frame

        fps = cam.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 1 <= fps <= 120:
            fps = 30.0
        write_frames(read, fps, record, stop, publish)


def write_frames(read, fps, record, stop, publish):
    writer = None
    try:
        while not stop.is_set():
            frame = read()
            timestamp = time.monotonic()
            if record:
                if writer is None:
                    size = frame.shape[1], frame.shape[0]
                    writer = recorder(record, fps, size)
                if frame.shape[:2] != size[::-1]:
                    raise RuntimeError("Video resolution changed while recording")
                writer.write(frame)
            publish((timestamp, frame))
    finally:
        if writer is not None:
            writer.release()


@contextmanager
def live(source, record: Path | None):
    # Only the producer touches OpenCV's capture and writer. The consumer
    # can fall behind without growing a queue of old camera frames.
    queue = Queue(maxsize=1)
    stop = Event()

    def publish(item):
        try:
            queue.get_nowait()
        except Empty:
            pass
        queue.put_nowait(item)

    def produce():
        try:
            read_frames(source, record, stop, publish)
        except Exception as error:
            publish(error)

    async def receive():
        deadline = time.monotonic() + 15
        while True:
            try:
                item = queue.get_nowait()
                break
            except Empty:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Timed out waiting for video") from None
                await asyncio.sleep(0.005)
        if isinstance(item, Exception):
            raise item
        return item

    thread = Thread(target=produce, daemon=True)
    thread.start()
    try:
        yield receive
    finally:
        stop.set()
        thread.join(timeout=11)


HAND_GAP_SECONDS = 0.5
MIN_SIGN_SECONDS = 0.5


def hand_intervals(frames, fps):
    """Return half-open intervals separated by at least half a second without hands."""
    start = last = None
    for index, frame in enumerate(frames):
        if not frame.any():
            continue
        if last is not None and index - last - 1 >= fps * HAND_GAP_SECONDS:
            yield start, last + 1
            start = None
        if start is None:
            start = index
        last = index
    if start is not None:
        yield start, last + 1


def last_sign_interval(frames, fps):
    # Ignore brief reappearances of hands at the end of a recording.
    minimum = max(8, math.ceil(fps * MIN_SIGN_SECONDS))
    selected = None
    for start, stop in hand_intervals(frames, fps):
        if stop - start >= minimum:
            selected = start, stop
    if selected is None:
        raise ValueError("No hand interval lasting at least half a second and eight frames")
    return selected


def clip_features(path: Path, extract, *, start_at=0.0, end_at=None, last_sign=False):
    """Read one isolated sign, optionally selecting a time range or final hand interval."""
    if not path.is_file():
        raise FileNotFoundError(path)
    frames = []
    with capture(str(path)) as cam:
        fps = cam.get(cv2.CAP_PROP_FPS)
        if (start_at or end_at is not None or last_sign) and not (math.isfinite(fps) and fps > 0):
            raise ValueError("Clip needs a known frame rate for time selection")
        index = 0
        while end_at is None or index < end_at * fps:
            ok, image = cam.read()
            if not ok:
                break
            if not start_at or index >= start_at * fps:
                frames.append(extract(image))
            index += 1
    if last_sign:
        first, stop = last_sign_interval(frames, fps)
        print(f"Selected hand interval from {first/fps:.2f} to {stop/fps:.2f} seconds")
        frames = frames[first:stop]
    if len(frames) < 8:
        raise ValueError("Selected clip needs at least eight readable frames")
    return frames


@contextmanager
def preview_recording(path):
    """Encode the rendered dashboard on its own timeline, opening on first frame."""
    if path is None:
        yield None
        return

    import av
    from fractions import Fraction
    from contextlib import ExitStack

    clock = Fraction(1, 1000)
    with ExitStack() as files:
        stream = None
        last = -1

        def write(image, timestamp):
            nonlocal stream, last, start, container
            if stream is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch(mode=0o600, exist_ok=False)
                container = files.enter_context(av.open(str(path), mode="w", format="mp4"))
                stream = container.add_stream("libx264", rate=16)
                stream.width, stream.height = image.shape[1], image.shape[0]
                stream.pix_fmt = "yuv420p"
                stream.time_base = stream.codec_context.time_base = clock
                stream.options = {"preset": "veryfast", "crf": "18", "tune": "zerolatency"}
                start = timestamp
                print(f"Recording silent preview to {path}", flush=True)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = last = max(last + 1, round((timestamp - start) * 1000))
            frame.time_base = clock
            for packet in stream.encode(frame):
                container.mux(packet)

        start = container = None
        try:
            yield write
        finally:
            if stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
