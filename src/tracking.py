"""Identités réservées par l'opérateur, horloge en secondes."""

import math
from collections import deque

import cv2
import numpy as np


def center(b):
    return ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)


def distance(zone, p):
    return cv2.pointPolygonTest(np.array(zone, np.float32), tuple(map(float, p)), True)


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / max(
        1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


class Track:
    def __init__(
        self,
        id: int,
        zone: str,
        polygon: list,
        seed: tuple,
        start: float,
        timeout=2,
        grace=1,
    ):
        self.id, self.zone, self.polygon = id, zone, polygon
        self.timeout, self.grace = timeout, grace
        self.cls, self.conf, self.box, self.hist = seed
        self.origin = self.pos = center(self.box)
        self.path = deque([self.pos], maxlen=180)
        self.last = self.tick = self.streak = start
        self.direction = "—"
        self.shift = self.seen = self.away = self.misses = 0
        self.outside = self.alarm = self.stable = False
        self.edge = None
        self.last_alarm = -100
        self.state = "INITIALISATION"

    def update(self, t: float, d=None):
        if t < self.tick:
            raise ValueError("Horodatage décroissant")
        delta = t - self.tick
        self.tick = t
        if self.outside:
            self.away += delta
        if d is None:
            self.misses += 1
            self.streak = self.edge = None
            gap = t - self.last
            if self.alarm or not self.stable:
                return
            self.state = "OCCULTATION" if gap <= self.grace else "MANQUANT"
            if (
                gap >= max(self.timeout, self.grace)
                and self.misses >= 2
                and t - self.last_alarm >= 3
            ):
                self.alarm = True
                self.last_alarm = t
                self.state = "RETIRÉ" if self.outside else "DISPARU"
                return (
                    "Critique",
                    "Disparition après sortie observée"
                    if self.outside
                    else "Disparition sans sortie confirmée",
                )
            return
        if not self.misses:
            self.seen += delta
        self.misses = 0
        if self.streak is None:
            self.streak = t
        self.last = t
        self.conf, self.box = d[1:3]
        old = self.pos
        self.pos = tuple(
            round(0.72 * x + 0.28 * y) for x, y in zip(center(self.box), old)
        )
        self.path.append(self.pos)
        self.shift = round(math.dist(self.pos, self.origin))
        dx, dy = np.subtract(self.pos, old)
        step = math.hypot(dx, dy)
        self.direction = (
            ("→" if dx > 0 else "←") if abs(dx) > abs(dy) else ("↓" if dy > 0 else "↑")
        )
        if step < 2:
            self.direction = "—"
        dist = distance(self.polygon, self.pos)
        if not self.stable:
            if dist < 0:
                self.streak = t
            if t - self.streak < 0.35:
                return
            self.stable = True
        if self.alarm and t - self.streak < 0.45:
            return
        if (not self.outside and dist < -4) or (self.outside and dist > 4):
            if self.edge is None:
                self.edge = t
            if t - self.edge >= 0.2:
                self.outside = not self.outside
                self.edge = None
                if self.outside:
                    self.state = "HORS ZONE"
                    return ("Attention", "Sortie de la zone")
                self.alarm = False
                self.state = "RETOUR"
                return ("Info", "Retour confirmé dans la zone")
        else:
            self.edge = None
        if self.alarm:
            if dist > 4 and not self.outside:
                self.alarm = False
                self.state = "RETOUR"
                return ("Info", "Objet de nouveau présent")
            self.state = "HORS ZONE"
            return
        self.state = (
            "HORS ZONE" if self.outside else ("MOUVEMENT" if step >= 2 else "PRÉSENT")
        )


def associate(tracks: list, detections: list, hybrid=True) -> dict:
    """Appariement glouton exclusif avec histogramme de référence fixe."""
    candidates = []
    for tr in tracks:
        for j, (k, score, b, hist) in enumerate(detections):
            if tr.cls != k:
                continue
            overlap = iou(tr.box, b)
            if hybrid:
                sim = float(hist @ tr.hist)
                gap = math.dist(tr.pos, center(b)) / max(20, math.dist(b[:2], b[2:]))
                if sim < 0.4 or (
                    overlap < 0.05 and (sim < 0.82 or (gap > 1.25 and tr.misses < 2))
                ):
                    continue
                rank = 0.45 * overlap + 0.4 * sim + 0.15 / (1 + gap)
            else:
                if overlap < 0.3:
                    continue
                rank = overlap
            candidates.append((-rank, tr.id, j))
    used = set()
    matches = {}
    for _, i, j in sorted(candidates):
        if i not in matches and j not in used:
            matches[i] = detections[j]
            used.add(j)
    return matches
