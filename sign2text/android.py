"""USB input from Sign2Text Bridge or an explicitly selected display capture."""

import os
import select
import shutil
import subprocess
import socket
import struct
from pathlib import Path
from contextlib import contextmanager
from time import monotonic

import numpy as np


WIDTH, HEIGHT, FPS = 800, 600, 20


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def decode(stream):
    """Convert a raw H.264 pipe into a fixed size, timestamped camera feed."""
    scale = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease"
    pad = f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    decoder = subprocess.Popen([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "h264",
        "-probesize", "32", "-analyzeduration", "0", "-flags", "low_delay",
        "-use_wallclock_as_timestamps", "1", "-i", "pipe:0",
        "-vf", f"fps={FPS},{scale},{pad}", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
    ], stdin=stream, stdout=subprocess.PIPE, bufsize=0)
    try:
        yield decoder.stdout
    finally:
        decoder.stdout.close()
        stop(decoder)


def read_image(stream):
    size = HEIGHT * WIDTH * 3
    data = bytearray()
    deadline = monotonic() + 8
    while len(data) < size:
        remaining = deadline - monotonic()
        if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
            raise RuntimeError("Android preview stalled. Check USB and keep HeyCyan in the foreground.")
        chunk = os.read(stream.fileno(), size - len(data))
        if not chunk:
            raise RuntimeError("Android screen recording ended. Check the phone or restart after 3 minutes.")
        data.extend(chunk)
    return np.frombuffer(data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)


@contextmanager
def display():
    """Read only from a single authorized USB device. Never touch the phone's storage."""
    if not shutil.which("adb") or not shutil.which("ffmpeg"):
        raise RuntimeError("USB preview needs adb and ffmpeg on PATH")
    check = subprocess.run(["adb", "-d", "get-state"], capture_output=True, text=True, timeout=10)
    if check.stdout.strip() != "device":
        raise RuntimeError("Connect one Android phone via USB and authorize debugging. " + check.stderr.strip())
    print("Capturing the entire Android display over USB. Keep HeyCyan full-screen.", flush=True)
    phone = subprocess.Popen([
        "adb", "-d", "exec-out", "screenrecord", "--output-format=h264", "--time-limit", "180", "-",
    ], stdout=subprocess.PIPE)
    try:
        with decode(phone.stdout) as stream:
            yield stream
    finally:
        phone.stdout.close()
        stop(phone)


@contextmanager
def forward(channel):
    """Forward one socket from the bridge app during this operation."""
    if not shutil.which("adb"):
        raise RuntimeError("Install Android platform tools and put adb on PATH.")
    adb = ["adb", "-d", "forward"]
    try:
        result = subprocess.run([*adb, "tcp:0", f"localabstract:org.sign2text.bridge.{channel}"],
                                capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ADB did not respond. Check the USB connection.") from exc
    port = result.stdout.strip()
    if result.returncode or not port.isdecimal() or not 0 < int(port) < 65536:
        raise RuntimeError("Connect and authorize one USB phone. " + result.stderr.strip())
    try:
        yield int(port)
    finally:
        try:
            removed = subprocess.run([*adb, "--remove", "tcp:" + port],
                                     capture_output=True, timeout=5)
            if removed.returncode:
                print("Check adb forward --list after USB disconnect.")
        except (OSError, subprocess.TimeoutExpired):
            print("USB forward cleanup failed. Check adb forward --list.")


@contextmanager
def bridge():
    with forward("rtsp") as port:
        yield f"rtsp://127.0.0.1:{port}/ch0"


def receive_clip(stream, output):
    total = 0
    while True:
        size = stream.read(4)
        if len(size) != 4:
            raise RuntimeError("No complete sign received. Tap Choose recorded sign in Sign2Text Bridge first.")
        count, = struct.unpack(">I", size)
        if count == 0:
            if not total:
                raise RuntimeError("Empty video received")
            return
        total += count
        if count > 65536 or total > 128 * 1024 * 1024:
            raise RuntimeError("Invalid chunk or video exceeds 128 MiB. Trim to one sign.")
        block = stream.read(count)
        if len(block) != count:
            raise RuntimeError("Video transfer interrupted")
        output.write(block)


@contextmanager
def phone_clip():
    # Seekable anonymous storage lets FFmpeg open MP4 files with a trailing index.
    with os.fdopen(os.memfd_create("sign2text-clip"), "w+b") as output:
        with forward("clip") as port:
            with socket.create_connection(("127.0.0.1", port), timeout=15) as sock:
                with sock.makefile("rb") as stream:
                    receive_clip(stream, output)
        output.seek(0)
        yield Path(f"/proc/self/fd/{output.fileno()}")
