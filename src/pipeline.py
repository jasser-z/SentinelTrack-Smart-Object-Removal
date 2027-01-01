"""Lecture et analyse séquentielles. Un seul travail en vol par source."""

import math
import time
import unicodedata

import cv2
import numpy as np

from src.tracking import associate


class Reader:
    def __init__(self, source):
        self.live = isinstance(source, int)
        self.cap = (
            cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if self.live
            and hasattr(cv2, "CAP_DSHOW")
            and __import__("sys").platform == "win32"
            else cv2.VideoCapture(source)
        )
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError("Caméra indisponible" if self.live else "Vidéo illisible")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 25
        self.length = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / self.fps
        self.start = time.monotonic()
        self.t = -1
        self.cascade = None

    def next(self, detector, size, threshold, privacy):
        ok, f = self.cap.read()
        if not ok:
            if self.t < 0 or self.live:
                raise ValueError("Aucune image disponible")
            return None
        h, w = f.shape[:2]
        scale = min(1, 1280 / w, 900 / h)
        f = cv2.resize(
            f, (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2))
        )
        t = (
            time.monotonic() - self.start
            if self.live
            else self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        )
        if not math.isfinite(t) or t <= self.t:
            t = max(0, self.t + 1 / self.fps)
        self.t = t
        if privacy:
            if self.cascade is None:
                self.cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
            for x, y, w, h in self.cascade.detectMultiScale(
                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 1.15, 5
            ):
                f[y : y + h, x : x + w] = cv2.GaussianBlur(
                    f[y : y + h, x : x + w], (61, 61), 20
                )
        return f, t, detector.detect(f, size, threshold)

    def close(self):
        self.cap.release()


def advance(tracks, ds, t, hybrid=True):
    matches = associate(tracks, ds, hybrid)
    events = []
    for a in tracks:
        event = a.update(t, matches.get(a.id))
        if event:
            events.append((a, *event))
    return events


def tag(image, text, x, y, background, occupied):
    """Keep the whole label inside the frame, including at the right edge."""
    h, w = image.shape[:2]
    clean = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    scale = min(
        0.62, max(0.1, (w - 14) / max(1, cv2.getTextSize(clean, 0, 1, 2)[0][0]))
    )
    (tw, th), base = cv2.getTextSize(clean, 0, scale, 2)
    width, height = tw + 14, th + base + 10
    left = max(0, min(x, w - width))
    top = max(0, min(y - height, h - height))
    # Reserve earlier labels and the clock. Prefer nearby rows for conflicts.
    rows = [top] + sorted(
        range(0, h - height + 1, height + 3), key=lambda row: abs(row - top)
    )
    for row in rows:
        if all(
            left + width <= a or left >= c or row + height <= b or row >= d
            for a, b, c, d in occupied
        ):
            top = row
            break
    else:
        return
    occupied.append((left, top, left + width, top + height))
    cv2.rectangle(
        image, (left, top), (left + width - 1, top + height - 1), background, -1
    )
    cv2.putText(
        image, clean, (left + 7, top + th + 5), 0, scale, (30, 23, 10), 2, cv2.LINE_AA
    )


def overlay(frame, t, zones, ds, tracks, names, points=()):
    f = frame.copy()
    tags = []
    cyan = (227, 209, 55)
    for name, pts in zones.items():
        shape = np.array(pts, np.int32)
        mask = f.copy()
        cv2.fillPoly(mask, [shape], cyan)
        cv2.addWeighted(mask, 0.09, f, 0.91, 0, f)
        cv2.polylines(f, [shape], True, cyan, 2, cv2.LINE_AA)
        tags.append((name, pts[0][0], max(pt[1] for pt in pts) + 34, cyan))
    if points:
        for p in points:
            cv2.circle(f, p, 5, cyan, -1)
        cv2.polylines(f, [np.array(points)], False, cyan, 2)
    for k, s, b, _ in ds:
        if any(a.box == b and not a.misses for a in tracks):
            continue
        cv2.rectangle(f, b[:2], b[2:], (255, 218, 137), 2)
        tags.append((f"{names[k]} {s:.0%}", b[0], b[1], (255, 218, 137)))
    for a in tracks:
        color = (
            (87, 74, 252)
            if a.alarm
            else ((40, 172, 251) if a.outside or a.misses else (130, 235, 36))
        )
        cv2.polylines(f, [np.array(a.path)], False, (255, 122, 31), 4, cv2.LINE_AA)
        cv2.circle(f, a.pos, 6, color, 2)
        x, y, r, d = a.box
        if not a.misses:
            cv2.rectangle(f, (x, y), (r, d), color, 3)
        label = f"#{a.id} " + (a.state if a.misses else f"{a.conf:.0%}")
        tags.append((label, x, y, color))
    occupied = [(0, 0, 150, 46)]
    for args in reversed(tags):
        tag(f, *args, occupied)
    cv2.rectangle(f, (12, 12), (145, 44), (42, 29, 13), -1)
    cv2.putText(
        f, "T + %06.2f s" % t, (22, 34), 0, 0.54, (250, 242, 230), 1, cv2.LINE_AA
    )
    return f


class SceneHealth:
    """Avertissements indicatifs. Ne modifie jamais les décisions de retrait."""

    def __init__(self):
        self.previous = None
        self.until = 0

    def check(self, f, t):
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype("float32")
        message = ""
        if g.std() < 6 or g.mean() < 12:
            message = "Image presque uniforme ou sombre • vérifier la caméra"
        elif self.previous is not None:
            (dx, dy), quality = cv2.phaseCorrelate(self.previous, g)
            if quality > 0.28 and math.hypot(dx, dy) > 5:
                self.until = t + 1.5
            if t < self.until:
                message = "Décalage global possible • vérifier le cadrage des zones"
        self.previous = g
        return message
