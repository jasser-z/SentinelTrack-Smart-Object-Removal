"""Scènes originales construites sans image externe. Coordonnées en pixels."""

import cv2 as c
import numpy as np

W, H = 960, 540


def background():
    y, x = np.indices((H, W))
    a = np.clip(1.07 - 0.35 * x / W - 0.13 * y / H, 0, 1)
    bg = (a[:, :, None] * [204, 196, 177]).astype("uint8")
    for i in range(30, 960, 65):
        c.line(bg, (i, 0), (i, 320), (175, 166, 150), 2)
    c.rectangle(bg, (0, 309), (960, 540), (128, 166, 201), -1)
    for j in range(310, 540):
        bg[j] = np.clip(
            bg[j].astype(float) + np.sin(j * 4) * 3 + (j - 310) * 0.14, 0, 255
        )
    return c.GaussianBlur(bg, (9, 9), 3)


BG = background()


def bottle(f, x, y, color):
    for i in range(270):
        r = int(
            np.interp(
                i,
                [0, 3, 26, 29, 61, 86, 104, 254, 266, 269],
                [19, 22, 22, 18, 18, 43, 46, 46, 42, 30],
            )
        )
        col = np.array(color if i > 27 else (36, 37, 34))
        if 113 < i < 203:
            col = np.array([234, 244, 241])
        u = np.arange(-r, r + 1) / r
        v = 0.9 - 0.24 * u - 0.32 * u * u
        f[y + i, x - r : x + r + 1] = np.clip(
            col * v[:, None] + (88 * np.exp(-(((u + 0.55) * 10) ** 2)))[:, None], 0, 255
        )
    c.putText(f, "AZUR", (x - 36, y + 156), 0, 0.85, (56, 54, 33), 2, c.LINE_AA)
    c.putText(f, "  500 ml", (x - 30, y + 178), 0, 0.4, (56, 54, 33), 1, c.LINE_AA)
    return (x - 46, y, x + 46, y + 270)


def scene(t, case="demo"):
    f = BG.copy()
    truth = []
    x = 300 + int(115 * np.clip((t - 2) / 1.6, 0, 1))
    if case == "static":
        x = 300
    if case not in ("static", "mask", "abrupt"):
        x += int(390 * np.clip((t - 6) / (0.4 if case == "fast" else 2), 0, 1))
    if t >= 12:
        x = 300
    hidden = (4 <= t < 4.85) or (case == "mask" and 6 < t < 10)
    removed = case not in ("static", "mask") and 8.5 <= t < 12
    if not removed:
        c.ellipse(f, (x + 29, 420), (80, 10), 0, 0, 360, (100, 136, 164), -1)
        box = bottle(f, x, 151, (195, 125, 29))
        if not hidden:
            truth.append((1, 39, box))
    if hidden:
        c.rectangle(f, (x - 100, 0), (x + 122, 535), (78, 70, 58), -1)
    if case == "pair":
        truth.append((2, 39, bottle(f, 154, 135, (32, 110, 182))))
    if case == "cup":
        c.ellipse(f, (164, 354), (33, 43), 0, 0, 360, (240, 240, 240), 14)
        c.rectangle(f, (64, 300), (159, 410), (240, 240, 240), -1)
        c.ellipse(f, (111, 300), (48, 12), 0, 0, 360, (35, 49, 60), -1)
        truth.append((2, 41, (63, 288, 204, 411)))
    if case == "dark":
        f = (f * 0.23).astype("uint8")
    if case in ("tilt", "shake"):
        m = c.getRotationMatrix2D(
            (480, 270), 8 if case == "tilt" else 5 * np.sin(t * 10), 0.93
        )
        f = c.warpAffine(f, m, (960, 540), borderMode=c.BORDER_REPLICATE)
        truth = [
            (
                n,
                k,
                c.boundingRect(
                    c.transform(
                        np.array([[[l, u], [r, u], [r, d], [l, d]]], np.float32), m
                    )
                ),
            )
            for n, k, (l, u, r, d) in truth
        ]
        truth = [(n, k, (l, u, l + w, u + h)) for n, k, (l, u, w, h) in truth]
    return f, truth


if __name__ == "__main__":
    v = c.VideoWriter("demo/atelier.mp4", c.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    for i in range(225):
        v.write(scene(i / 15)[0])
    v.release()
