"""Inference YOLO11 ONNX, redimensionnement isotrope et NMS par catégorie."""

import ast
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parents[1] / "models/yolo11n.onnx"
FR = {
    59: "Lit",
    43: "Couteau",
    44: "Cuillère",
    60: "Table",
    24: "Sac à dos",
    26: "Sac à main",
    28: "Valise",
    39: "Bouteille",
    41: "Tasse",
    63: "Ordinateur",
    64: "Souris",
    65: "Télécommande",
    66: "Clavier",
    67: "Téléphone",
    73: "Livre",
    76: "Ciseaux",
    74: "Horloge",
    0: "Personne",
}


class Detector:
    def __init__(self, cpu=False, model=MODEL):
        if not Path(model).is_file():
            raise FileNotFoundError("Modèle ONNX introuvable")
        self.model = str(model)
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = 4
        gpu = (
            not cpu
            and not os.getenv("SENTINEL_CPU")
            and "CUDAExecutionProvider" in ort.get_available_providers()
        )
        if gpu:
            try:
                import sys

                bins = list(
                    (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin")
                )
                if bins:
                    os.environ["PATH"] = os.pathsep.join(
                        [*map(str, bins), os.environ["PATH"]]
                    )
                ort.preload_dlls(directory="")
                self.net = ort.InferenceSession(
                    self.model,
                    self.options,
                    providers=[
                        ("CUDAExecutionProvider", {"gpu_mem_limit": 2147483648}),
                        "CPUExecutionProvider",
                    ],
                )
            except Exception:
                logging.exception("CUDA indisponible")
                gpu = False
        if not gpu:
            self.fallback()
        self.names = ast.literal_eval(
            self.net.get_modelmeta().custom_metadata_map["names"]
        )
        self.names.update(FR)
        self.ms = 0

    def fallback(self):
        self.net = ort.InferenceSession(
            self.model, self.options, providers=["CPUExecutionProvider"]
        )

    @property
    def device(self):
        return self.net.get_providers()[0].replace("ExecutionProvider", "")

    def detect(self, frame: np.ndarray, size=640, threshold=0.25) -> list:
        start = time.perf_counter()
        h, w = frame.shape[:2]
        scale = size / max(h, w)
        x, y = round(w * scale), round(h * scale)
        a, b = (size - x) // 2, (size - y) // 2
        im = np.full((size, size, 3), 114, np.uint8)
        im[b : b + y, a : a + x] = cv2.resize(frame, (x, y))
        inputs = {"images": cv2.dnn.blobFromImage(im, 1 / 255, swapRB=True)}
        try:
            pred = self.net.run(None, inputs)[0][0].T
        except Exception:
            if self.device == "CPU":
                raise
            logging.exception("Repli CPU")
            self.fallback()
            pred = self.net.run(None, inputs)[0][0].T
        scores = pred[:, 4:].max(1)
        rows = pred[scores >= threshold]
        scores = scores[scores >= threshold]
        result = []
        if len(rows):
            ids = rows[:, 4:].argmax(1)
            boxes = rows[:, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2 + [a, b]
            boxes /= scale
            for i in cv2.dnn.NMSBoxesBatched(
                boxes.tolist(), scores.tolist(), ids.tolist(), threshold, 0.45
            ):
                x, y, dx, dy = boxes[i]
                l, t, r, d = (
                    max(0, int(x)),
                    max(0, int(y)),
                    min(w, int(x + dx)),
                    min(h, int(y + dy)),
                )
                if r - l < 4 or d - t < 4:
                    continue
                crop = frame[t:d, l:r]
                hist = cv2.calcHist(
                    [cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)],
                    [0, 1],
                    None,
                    [18, 8],
                    [0, 180, 0, 256],
                )
                result.append(
                    (
                        int(ids[i]),
                        float(scores[i]),
                        (l, t, r, d),
                        cv2.normalize(hist, hist).flatten(),
                    )
                )
        self.ms = 1000 * (time.perf_counter() - start)
        return result
