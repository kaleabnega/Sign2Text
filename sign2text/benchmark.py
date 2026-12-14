"""Score continuous playback without passing clip boundaries or labels to recognition."""
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video import capture

ROOT = Path(__file__).resolve().parents[1] / "livestream-test"
WINDOW = "Sign2Text - point the glasses at the signer"
LEAD = 3.0
GAP = 2.0
FPS = 15  # test player at half the source speed


@dataclass
class Trial:
    label: str
    start: float
    end: float
    frames: list


def load_trials(root=ROOT):
    items = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    trials = []
    start = LEAD
    for item in items:
        path = root / "clips" / item["file"]
        if not path.is_file():
            raise ValueError(f"Missing test clip {path}. See livestream-test/README.md.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Unexpected test clip contents in {path}")
        frames = []
        with capture(str(path)) as cam:
            while True:
                ok, frame = cam.read()
                if not ok:
                    break
                frames.append(frame)
        if not frames or len(frames) != item["frames"]:
            raise ValueError(f"Incomplete clip {path}")
        end = start + len(frames) / FPS
        trials.append(Trial(item["name"].upper(), start, end, frames))
        start = end + GAP
    if len({trial.label for trial in trials}) != len(trials) or not trials:
        raise ValueError("Use one test clip per distinct label.")
    return trials


class Benchmark:
    def __init__(self, trials, *, model="bundled", threshold=0.90):
        self.trials = trials
        self.model = model
        self.threshold = threshold
        self.duration = trials[-1].end + GAP
        self.samples = []
        self.events = []
        self.gaps = []
        self.elapsed = 0.0
        self.blank = np.full_like(trials[0].frames[0], 18)

    def stimulus(self, t):
        for trial in self.trials:
            if trial.start <= t < trial.end:
                return trial.frames[min(int((t-trial.start)*FPS), len(trial.frames)-1)]
        return self.blank

    def observe(self, sample_time, features, result, decision_time):
        self.samples.append((float(sample_time), bool(features.any())))
        if result:
            self.events.append({"label": result.prediction, "score": float(result.confidence),
                                "time_s": float(decision_time)})

    def summary(self, mode, *, partial=False):
        rows = []
        seen = tracked = duplicates = 0
        for trial in self.trials:
            if partial and self.elapsed < trial.end + GAP:
                break
            hands = [hit for t, hit in self.samples if trial.start <= t < trial.end]
            seen += len(hands)
            tracked += sum(hands)
            # Include the following pause to credit decisions on hand release.
            events = [e for e in self.events if trial.start <= e["time_s"] < trial.end + GAP]
            labels = [e["label"] for e in events]
            duplicates += len(labels) - len(set(labels))
            first = next((e for e in events if e["label"] == trial.label), None)
            rows.append(dict(expected=trial.label, outputs=labels, exact=labels == [trial.label],
                             hands=sum(hands), samples=len(hands),
                             decision_after_end_s=round(first["time_s"]-trial.end, 3) if first else None))
        return dict(mode=mode, model=self.model, threshold=self.threshold, complete=not partial,
                    planned=len(self.trials), gaps=self.gaps,
                    trials=rows, exact=sum(r["exact"] for r in rows),
                    duplicates=duplicates, events=self.events, hands=tracked, samples=seen,
                    outside=sum(e["time_s"] < self.trials[0].start or
                                e["time_s"] >= self.duration for e in self.events))

    def report(self, mode, path=None, *, partial=False):
        summary = self.summary(mode, partial=partial)
        if partial:
            print(f"Interrupted playback. Scoring {len(summary['trials'])} of {len(self.trials)} trials.")
        print(f"\n{mode}   |   expected → predicted   |   tracked samples   |   decision vs. end")
        for row in summary["trials"]:
            delta = row["decision_after_end_s"]
            timing = f"{delta:+.2f}s" if delta is not None else "—"
            print(f"{row['expected']:12} → {', '.join(row['outputs']) or 'silent':24} "
                  f"{row['hands']:3}/{row['samples']:<3}  {timing}")
        print(f"Exact {summary['exact']}/{len(summary['trials'])}, duplicates {summary['duplicates']}, "
              f"outside trials {summary['outside']}, hands during signs "
              f"{summary['hands']}/{summary['samples']}.")
        if path:
            data = json.dumps(summary, indent=2, allow_nan=False)
            with path.open("x", encoding="utf-8") as out:
                out.write(data + "\n")
        return summary


def replay(benchmark, recognize, extract, report, side=500, sample_rate=13, preview=None,
           save=None, display=True):
    """Synthetic camera framing at a fixed sample rate, optional paced visualization."""
    canvas = np.full((1200, 1600, 3), 36, np.uint8)
    y, x = (1200-side)//2, (1600-side)//2 + 100
    for t in np.arange(0, benchmark.duration, 1/sample_rate):
        canvas[y:y+side, x:x+side] = cv2.resize(benchmark.stimulus(t), (side, side))
        started = time.monotonic()
        features = extract(canvas)
        result = recognize.push(features, timestamp=float(t))
        benchmark.observe(t, features, result, t)
        if preview:
            elapsed = (time.monotonic() - started) * 1000
            # Magnify only the display, keeping the detector input identical.
            hands = [p - [x, y, 0] for p in extract.geometry]
            view = preview.render(canvas[y:y+side, x:x+side], hands, t, result, elapsed,
                                  recognize.status)
            if save:
                save(view, t)
            delay = round(1000 * (1/sample_rate - (time.monotonic() - started)))
            if display and not preview.show(view, delay):
                benchmark.elapsed = float(t)
                return benchmark.report("Simulated camera", report, partial=True)
    return benchmark.report("Simulated camera", report)


class Display:
    """Show the reference only after the first camera frame. No frame recording."""
    def __init__(self, benchmark):
        self.benchmark = benchmark
        self.start = None
        self.previous = None
        self.canvas = np.empty((720, 1240, 3), dtype=np.uint8)
        self.last_trial = None

    def render(self, elapsed):
        # Put the telemetry beside the source. Never draw on the test clip or
        # expose the incoming camera image on the laptop screen.
        view = self.canvas
        view.fill(18)
        view[:, 260:980] = cv2.resize(self.benchmark.stimulus(elapsed), (720, 720))
        recent = [seen for t, seen in self.benchmark.samples if elapsed - .35 <= t <= elapsed]
        visible = any(recent)
        green = (163, 233, 103)
        pale = (212, 219, 218)

        def text(label, x, y, color=pale, size=.62):
            cv2.putText(view, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)

        cv2.circle(view, (48, 289), 11, green if visible else (112, 112, 112), -1)
        text("Hands visible" if visible else "No hands", 70, 296, green if visible else pale)
        text("Last prediction", 34, 371)
        events = self.benchmark.events
        text(events[-1]["label"] if events else "-", 34, 411, green, .76)
        trials = self.benchmark.trials
        index = next((i for i, t in enumerate(trials) if t.start <= elapsed < t.end + GAP), None)
        if index is not None:
            trial = trials[index]
            if index != self.last_trial:
                print(f"Displaying {trial.label} ({index+1}/{len(trials)})", flush=True)
                self.last_trial = index
            text(f"Sign {index+1} / {len(trials)}", 1006, 296)
            text(trial.label if elapsed < trial.end else "Pause", 1006, 336, green, .78)
        else:
            text("Center the glasses on this screen", 365, 355, pale, .88)
        text("Q to stop", 1006, 681, size=.5)
        return view

    def show(self):
        if self.start is None:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.imshow(WINDOW, self.render(0))
            cv2.waitKey(1)
            self.start = time.monotonic()
        now = time.monotonic()
        # Playback is driven by camera arrivals. After a stall, resume at the
        # displayed frame instead of fast-forwarding past unseen gestures.
        if self.previous is not None and now - self.previous > .5:
            pause = now - self.previous
            self.start += pause
            self.benchmark.gaps.append({"at_s": self.benchmark.elapsed, "duration_s": pause})
            print(f"Playback paused for {pause:.2f}s during camera interruption.", flush=True)
        self.previous = now
        elapsed = self.benchmark.elapsed = now - self.start
        if elapsed >= self.benchmark.duration:
            return False
        cv2.imshow(WINDOW, self.render(elapsed))
        if cv2.waitKey(1) & 0xFF in (27, ord("q")) or cv2.getWindowProperty(
                WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            raise RuntimeError("Benchmark stopped early, no complete score.")
        return True
