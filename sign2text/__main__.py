"""Run the laptop pipeline with python -m sign2text."""

import argparse
import asyncio
import math
import os
import sys
import time
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from dbus_fast import DBusError

from . import android, audio, benchmark, glasses, video
from .graphics import Preview
from .landmarks import detector, live_detector
from .model import CACHE, Classifier
from .recognition import Recognizer

LIVE_MODEL = Path(__file__).parent / "weights" / "camera-v1.pt"


def arguments():
    parser = argparse.ArgumentParser(description="Recognize Arabic signs and speak their English labels")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--devices", action="store_true", help="list local video and audio devices")
    mode.add_argument("--demo", action="store_true", help="run a cached validation sign without a camera")
    mode.add_argument("--test-audio", action="store_true", help="say Happy on the selected output")
    mode.add_argument("--glasses", metavar="NAME", help="start M02S preview and use its speaker")
    mode.add_argument("--source", help="live camera number, /dev/video path or RTSP/HTTP URL")
    mode.add_argument("--bridge", action="store_true", help="use Sign2Text Bridge over USB (glasses video only)")
    mode.add_argument("--android", action="store_true", help="capture the Android display over USB (3 min)")
    mode.add_argument("--phone-clip", action="store_true", help="receive one selected sign via USB")
    mode.add_argument("--clip", type=Path, help="classify one recorded sign")
    mode.add_argument("--benchmark", action="store_true", help="score the ten clips in a simulated camera view")
    parser.add_argument("--live-test", action="store_true", help="display and score all ten clips during --bridge")
    parser.add_argument("--report", type=Path, help="write a new JSON file with benchmark results")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--candidate", type=Path, help="evaluate a locally trained candidate model")
    weights.add_argument("--original-model", action="store_true",
                         help="use the original hand checkpoint for live input or simulated playback")
    parser.add_argument("--start-at", type=float, metavar="SEC", help="first second of the sign in a clip")
    parser.add_argument("--end-at", type=float, metavar="SEC", help="exclusive end time in a clip")
    parser.add_argument("--last-sign", action="store_true", help="use the last hand interval lasting at least 0.5 seconds")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--speaker", help="exact PipeWire node name or description")
    output.add_argument("--phone-audio", action="store_true",
                        help="send speech back over USB to the glasses paired to Android")
    output.add_argument("--mute", action="store_true", help="print predictions without speech")
    parser.add_argument("--record", type=Path, metavar="OUT.mp4", help="save live video without audio")
    parser.add_argument("--record-preview", type=Path, metavar="OUT.mp4",
                        help="save the rendered dashboard as silent MP4, with or without --preview")
    parser.add_argument("--preview", action="store_true", help="show live video or benchmark replay, press q to finish")
    parser.add_argument("--seconds", type=float, help="stop after this many seconds of live video")
    parser.add_argument("--confidence", type=float, default=0.90, help="minimum score (default 0.90)")
    args = parser.parse_args()
    if args.record_preview:
        if args.live_test or not (args.bridge or args.source or args.android or args.glasses or args.benchmark):
            parser.error("--record-preview requires live video or --benchmark, excluding --live-test")
        if args.record_preview.suffix.lower() != ".mp4" or args.record_preview.exists():
            parser.error("choose an unused .mp4 filename for --record-preview")
        if args.record and args.record.resolve() == args.record_preview.resolve():
            parser.error("use separate files for raw and rendered recordings")
    if args.live_test and (not args.bridge or args.preview or args.seconds is not None or args.record):
        parser.error("--live-test needs --bridge and manages display, duration and privacy itself")
    if args.report and (not (args.benchmark or args.live_test) or args.report.exists()
                        or not args.report.parent.is_dir()):
        parser.error("choose a new --report path in an existing folder with --benchmark or --live-test")
    if args.candidate and (args.demo or args.devices or args.test_audio):
        parser.error("--candidate requires video or --benchmark")
    if args.original_model and (args.demo or args.devices or args.test_audio or args.clip or args.phone_clip):
        parser.error("--original-model applies to live input or --benchmark")
    if args.benchmark:
        if args.speaker or args.phone_audio:
            parser.error("--benchmark runs offline without audio")
        args.mute = True
    timed = args.start_at is not None or args.end_at is not None
    if (timed or args.last_sign) and not (args.clip or args.phone_clip):
        parser.error("clip selection requires --clip or --phone-clip")
    if timed and args.last_sign:
        parser.error("use either a time range or --last-sign")
    if args.start_at is None:
        args.start_at = 0.0
    if not math.isfinite(args.start_at) or args.start_at < 0:
        parser.error("--start-at must be nonnegative")
    if args.end_at is not None and (not math.isfinite(args.end_at) or args.end_at <= args.start_at):
        parser.error("--end-at must be greater than the start time")
    if args.glasses and not args.mute and not args.speaker:
        args.speaker = args.glasses
    if args.phone_audio and not args.bridge:
        parser.error("--phone-audio requires --bridge")
    if not args.devices and not args.speaker and not args.phone_audio and (not args.mute or args.test_audio):
        parser.error("select --speaker NAME, --phone-audio with --bridge, or --mute for video")
    if (args.record or (args.preview and not args.benchmark) or args.seconds is not None) and not (args.android or args.bridge or args.source or args.glasses):
        parser.error("--record, --preview and --seconds require live video")
    if args.record and (args.record.suffix.lower() != ".mp4" or args.record.exists()):
        parser.error("choose an unused .mp4 filename")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive")
    if (args.preview or args.live_test) and not os.environ.get("DISPLAY"):
        parser.error("preview and live testing need a desktop display")
    if args.source and not (args.source.isdecimal() or args.source.startswith(
            ("/dev/video", "rtsp://", "http://", "https://"))):
        parser.error("use --clip for a recorded sign or --source for a camera or stream")
    return args


def announce(result, speak):
    label = f"{result.prediction}  {result.confidence:.1%}"
    print(label, flush=True)
    speak(result.prediction)
    return label


async def stream(source, args, recognize, extract, speak, test=None):
    first = previous = None
    next_sample = 0
    path = getattr(args, "record_preview", None)
    preview = Preview() if args.preview or path else None
    samples = tracked = 0
    display = benchmark.Display(test) if test else None
    with video.preview_recording(path) as save, video.live(source, args.record) as receive:
        while True:
            timestamp, frame = await receive()
            if first is None:
                print(f"Receiving {frame.shape[1]}x{frame.shape[0]} video. Ctrl+C to stop.", flush=True)
                first = timestamp
            if args.seconds and timestamp - first >= args.seconds:
                print(f"Hands detected in {tracked} of {samples} live samples.")
                return
            if display and not display.show():
                return
            if timestamp < next_sample:
                continue
            if previous is not None and timestamp - previous > 0.5 and hasattr(extract, "reset"):
                extract.reset()
            if previous is None or timestamp - previous > 0.5:
                next_sample = timestamp
            previous = timestamp
            next_sample = max(next_sample + 1 / 16, timestamp)
            started = time.monotonic()
            features = extract(frame)
            samples += 1
            tracked += int(features.any())
            result = recognize.push(features, timestamp=timestamp)
            elapsed_ms = (time.monotonic() - started) * 1000
            if display:
                test.observe(timestamp - display.start, features, result, time.monotonic() - display.start)
            speak()  # propagate playback errors, schedule any pending label
            if result:
                announce(result, speak)
            if preview:
                image = preview.render(frame, extract.geometry, timestamp, result, elapsed_ms,
                                       recognize.status)
                if save:
                    save(image, timestamp)
                if args.preview and not preview.show(image):
                    return


async def run(args):
    if args.devices:
        for path in sorted(Path("/sys/class/video4linux").glob("video*")):
            print(f"/dev/{path.name}  {(path / 'name').read_text().strip()}")
        for name, description in audio.outputs().items():
            print(f"{name}  {description}")
        return
    if args.test_audio:
        with audio.speech(args.speaker) as speak:
            speak("HAPPY")
        return
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    extract_frames = detector if args.clip or args.phone_clip else live_detector
    weights = args.candidate
    if not weights and not (args.clip or args.phone_clip or args.demo or args.original_model):
        weights = LIVE_MODEL
    if weights:
        from training.candidate import Candidate
        model = Candidate(weights)
        if model.holistic and (args.preview or args.record_preview):
            raise ValueError("The interactive preview requires a hand-only model")
        if model.holistic:
            from training.extract import holistic_detector
            extract_frames = holistic_detector
    else:
        model = Classifier()
    recognize = Recognizer(model, args.confidence)
    if args.demo:
        sequence = np.load(CACHE / "val_sequences.npy", mmap_mode="r")[16].copy()
        result = recognize.classify(sequence)
        if not result:
            raise RuntimeError("No confident prediction for the cached sign")
        print("Cached validation example (camera off)", flush=True)
        with audio.speech(args.speaker) as speak:
            announce(result, speak)
        return
    test = None
    if args.benchmark or args.live_test:
        test = benchmark.Benchmark(benchmark.load_trials(),
                                   model=weights.name if weights else "bundled",
                                   threshold=args.confidence)
    with extract_frames() as extract:
        if args.benchmark:
            try:
                with video.preview_recording(args.record_preview) as save:
                    preview = Preview(replay=True) if args.preview or save else None
                    benchmark.replay(test, recognize, extract, args.report, preview=preview,
                                     save=save, display=args.preview)
            finally:
                if args.preview:
                    cv2.destroyAllWindows()
            return
        if args.clip or args.phone_clip:
            with audio.speech(args.speaker) as speak:
                source = android.phone_clip() if args.phone_clip else nullcontext(args.clip)
                with source as path:
                    frames = video.clip_features(path, extract, start_at=args.start_at,
                                                 end_at=args.end_at, last_sign=args.last_sign)
                result = recognize.classify(frames)
                if result:
                    announce(result, speak)
                else:
                    print("No confident sign detected.")
            return

        async with AsyncExitStack() as session:
            if args.glasses:
                source = await session.enter_async_context(glasses.preview(args.glasses))
            elif args.bridge:
                source = session.enter_context(android.bridge())
            elif args.android:
                source = "android"
            else:
                source = int(args.source) if args.source.isdecimal() else args.source
            with audio.speech(args.speaker, phone=args.phone_audio) as speak:
                try:
                    await stream(source, args, recognize, extract, speak, test)
                except (KeyboardInterrupt, asyncio.CancelledError, RuntimeError, OSError, cv2.error):
                    if test and test.samples:
                        test.report("Live glasses camera", args.report, partial=True)
                    raise
                else:
                    if test:
                        test.report("Live glasses camera", args.report)
                finally:
                    if args.preview or args.live_test:
                        cv2.destroyAllWindows()


def main():
    args = arguments()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("Stopped.")
    except (DBusError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"Sign2Text: {exc or type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
