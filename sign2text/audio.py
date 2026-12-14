"""Offline English speech directed to one explicit PipeWire output."""

import json
import re
import shutil
import socket
import struct
import subprocess
import wave
from time import monotonic, sleep
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from . import android


def run(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True, timeout=8).stdout
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{args[0]} failed: {exc.stderr.strip() or exc.returncode}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{args[0]} timed out. Check the glasses connection.") from exc


def outputs() -> dict[str, str]:
    sinks = {}
    for item in json.loads(run("pw-dump")):
        props = item.get("info", {}).get("props", {})
        if props.get("media.class") == "Audio/Sink" and "node.name" in props:
            sinks[props["node.name"]] = props.get("node.description", "")
    return sinks


def resolve_output(name: str) -> str:
    sinks = outputs()
    if name in sinks:
        return name
    matches = [key for key, description in sinks.items() if description.casefold() == name.casefold()]
    if len(matches) == 1:
        return matches[0]
    raise RuntimeError(f"No unique active audio output for {name!r}. Connect the glasses and run --devices.")


def synthesize(label: str, path: Path):
    # Only allow English words in the FFmpeg filter expression.
    if not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+)*", label):
        raise ValueError(f"Unsupported speech label: {label!r}")
    run("ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
        f"flite=text='{label.lower()}':voice=slt", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
        "-y", str(path))


def play(sink: str, path: Path):
    if sink not in outputs():
        raise RuntimeError("Glasses audio disconnected. Reconnect and restart.")
    run("pw-play", "--target", sink, "--properties",
        "{ node.dont-fallback = true node.dont-reconnect = true }", str(path))


@contextmanager
def _phone_connection(port):
    """ADB accepts local connections even before the phone opens its listener."""
    deadline = monotonic() + 60
    waiting = False
    while True:
        with socket.create_connection(("127.0.0.1", port), timeout=8) as sock:
            try:
                ready = sock.recv(1)
            except ConnectionResetError:
                ready = b""
            if ready == b"\x01":
                yield sock
                return
        if ready or monotonic() >= deadline:
            raise RuntimeError("Phone audio unavailable. Check glasses media audio, restart "
                               "preview in Sign2Text Bridge and keep the app open.")
        if not waiting:
            print("Waiting up to 60 seconds for Sign2Text Bridge. Tap Start preview "
                  "and keep the app open until Ready for USB and throughout playback.", flush=True)
            waiting = True
        sleep(1)


@contextmanager
def phone_output():
    """Stream short, offline-synthesized utterances to the paired A2DP device."""
    with android.forward("speech") as port:
        with _phone_connection(port) as sock:
            def send(path):
                with wave.open(str(path), "rb") as sound:
                    pcm = sound.readframes(sound.getnframes())
                if not 0 < len(pcm) <= 48000 * 2 * 4:
                    raise RuntimeError("Speech must be at most four seconds.")
                sock.sendall(struct.pack(">I", len(pcm)) + pcm)
                if sock.recv(1) != b"\x01":
                    raise RuntimeError("Phone lost the glasses audio route or playback failed.")

            print("Speech output via USB to Android glasses audio", flush=True)
            yield send


@contextmanager
def laptop_output(name):
    sink = resolve_output(name)
    print(f"Speech output: {sink}", flush=True)
    yield lambda path: play(sink, path)


@contextmanager
def speech(name: str | None, *, phone=False):
    """One worker, one pending utterance at most. Surface failures on the main loop."""
    if name is None and not phone:
        yield lambda label=None: None
        return
    for binary in (("ffmpeg",) if phone else ("ffmpeg", "pw-play", "pw-dump")):
        if not shutil.which(binary):
            raise RuntimeError(f"{binary} is required for speech. See README or use --mute.")
    route = phone_output() if phone else laptop_output(name)
    with route as output, TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as worker:
        def speak(label):
            wav = Path(directory) / f"{label}.wav"
            if not wav.exists():
                synthesize(label, wav)
            output(wav)

        playing = pending = None

        def update(label=None):
            nonlocal playing, pending
            if label:
                pending = label
            if playing is not None and playing.done():
                playing.result()
                playing = None
            if pending and playing is None:
                playing = worker.submit(speak, pending)
                pending = None

        yield update
        if playing is not None:
            playing.result()
        if pending:
            speak(pending)
