"""OpenCV raster display. Input coordinates are source pixels with wrist-relative depth."""
from collections import deque
import math
import time

import cv2
import numpy as np

INK = (25, 20, 16)
PANEL = (39, 32, 26)
WHITE = (248, 245, 238)
MUTED = (185, 169, 150)
COLORS = ((188, 231, 83), (85, 174, 255))
EDGES = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (17, 0)]
EDGES += [(i, i+1) for base in range(1, 21, 4) for i in range(base, base+3)]
AA = cv2.LINE_AA
WINDOW = "Sign2Text"


def project(points, yaw, pitch, radius):
    """Center each hand, rotate around Y then X and project from four radii away."""
    a, b = np.radians([yaw, pitch])
    c, s = math.cos(a), math.sin(a)
    ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = math.cos(b), math.sin(b)
    rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    xyz = (points - points.mean(axis=0)) @ (rx @ ry).T
    xyz /= max(1e-6, np.linalg.norm(xyz, axis=1).max())
    xyz[:, :2] *= radius * 4 / (4 + xyz[:, 2:])
    return xyz


def skeleton(view, xyz, color, model=False):
    xy = np.rint(xyz[:, :2]).astype(int)
    # Painter's algorithm, far bones first. Smaller z is nearer the camera.
    for i, j in sorted(EDGES, key=lambda e: -sum(xyz[k, 2] for k in e)):
        width = 5 if model else 2
        cv2.line(view, xy[i], xy[j], INK, width+2, AA)
        cv2.line(view, xy[i], xy[j], color, width, AA)
    for i in np.argsort(-xyz[:, 2]):
        r = round(6 - 2*xyz[i, 2]) if model else 3
        cv2.circle(view, xy[i], r+1, INK, -1, AA)
        cv2.circle(view, xy[i], r, WHITE if i % 4 else color, -1, AA)


class Preview:
    def __init__(self, replay=False):
        self.replay = replay
        self.yaw, self.pitch = 25, -12
        self.overlay = self.trails = True
        self.paths = [deque(maxlen=24) for _ in COLORS]
        self.previous = {}
        self.times = deque(maxlen=16)
        self.last = -math.inf
        self.shape = None
        self.result = None
        self.opened = False

    def key(self, code):
        if code in (27, ord('q')):
            return False
        if code == ord('t'):
            self.trails = not self.trails
        if code == ord('h'):
            self.overlay = not self.overlay
        if code == ord('r'):
            self.yaw, self.pitch = 25, -12
        self.yaw += 5 * ((code == ord('d')) - (code == ord('a')))
        self.pitch += 5 * ((code == ord('s')) - (code == ord('w')))
        return True

    def track(self, points, t, shape):
        # Detector order can change. Match the closest wrists within a short gate.
        if shape != self.shape or not 0 < t - self.last <= .25:
            self.previous.clear()
        self.shape, self.last = shape, t
        active = {}
        remaining = set(range(len(points)))
        pairs = sorted((np.linalg.norm(old - hand[0, :2]), slot, i)
                       for slot, old in self.previous.items() for i, hand in enumerate(points))
        for distance, slot, i in pairs:
            if distance < 140 and slot not in active and i in remaining:
                active[slot] = points[i]
                remaining.remove(i)
        for slot, path in enumerate(self.paths):
            if slot not in active:
                path.clear()
                if remaining:
                    active[slot] = points[remaining.pop()]
            if slot in active:
                path.append((t, active[slot][[4, 8, 12, 16, 20], :2].round().astype(int)))
                while t - path[0][0] > .55:
                    path.popleft()
        self.previous = {slot: hand[0, :2] for slot, hand in active.items()}
        return active

    def render(self, frame, hands, t, prediction, elapsed_ms, status=""):
        out = np.full((720, 1200, 3), INK, np.uint8)
        def text(label, x, y, size=.57, color=MUTED, weight=1):
            cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, AA)

        self.times.append(t if self.replay else time.monotonic())
        fps = (len(self.times)-1) / max(.001, self.times[-1] - self.times[0])
        if prediction:
            self.result = prediction
        text("Sign2Text", 24, 43, .9, WHITE, 2)
        text("SIMULATED REPLAY" if self.replay else "LIVE PREVIEW", 206, 41, .55, COLORS[0])
        count = "1 hand" if len(hands) == 1 else f"{len(hands)} hands"
        rate_label = "replay" if self.replay else "preview"
        text(f"{count}    /    {fps:.1f} {rate_label} fps    /    {elapsed_ms:.0f} ms processing",
             565, 41, .53, WHITE)
        video = out[72:648, 24:792]
        h, w = frame.shape[:2]
        scale = min(768/w, 576/h)
        dw, dh = max(1, round(w*scale)), max(1, round(h*scale))
        x, y = (768-dw)//2, (576-dh)//2
        video[y:y+dh, x:x+dw] = cv2.resize(frame, (dw, dh))
        mapped = [hand * [dw/w, dh/h, dw/w] + [x, y, 0] for hand in hands]
        active = self.track(mapped, t, (h, w))
        out[72:476, 812:1176] = PANEL
        if status:
            text(status, 832, 462, .49, COLORS[0])
        text("3D HAND VIEW", 834, 108, .55, WHITE)
        text("Relative depth", 1034, 108, .48)
        for i in range(834, 1160, 20):
            for j in range(140, 442, 20):
                out[j:j+2, i:i+2] = (65, 55, 45)
        if not active:
            text("Waiting for hands", 902, 294, .65)
        for slot, hand in active.items():
            color = COLORS[slot]
            if self.trails:
                path = list(self.paths[slot])
                for (start, before), (_, after) in zip(path, path[1:]):
                    ink = tuple(int(v * (1 - (t-start)*1.4)) for v in color)
                    for a, b in zip(before, after):
                        cv2.line(video, a, b, ink, 2, AA)
            if self.overlay:
                skeleton(video, hand, color)
            single = len(active) == 1
            xyz = project(hand, self.yaw, self.pitch, 133 if single else 80)
            xyz[:, :2] += [994 if single else 904 + slot*180, 282]
            skeleton(out, xyz, color, model=True)
        out[482:648, 812:1176] = PANEL
        text("LAST RECOGNIZED SIGN", 834, 518, .54)
        if self.result:
            text(self.result.prediction.title(), 834, 576, 1.12, WHITE, 2)
            text(f"{self.result.confidence:.1%} confidence", 834, 622, .62, COLORS[0])
        else:
            text("Awaiting a sign", 834, 583, .85, WHITE)
        text("A/D  Rotate     W/S  Tilt     R  Reset", 24, 692)
        text(f"H  Skeleton {'on' if self.overlay else 'off'}     T  Trails {'on' if self.trails else 'off'}", 492, 692)
        text("Q  Exit", 1109, 692, .57, WHITE)
        return out

    def show(self, image, delay=1):
        if not self.opened:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1000, 600)
            self.opened = True
        cv2.imshow(WINDOW, image)
        return (self.key(cv2.waitKey(max(1, delay)) & 255)
                and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1)
