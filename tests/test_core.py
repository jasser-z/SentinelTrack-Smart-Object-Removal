import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from experiments.scenes import scene
from src.detection import Detector
from src.pipeline import Reader, advance, overlay
from src.storage import Evidence, Store
from src.tracking import Track, associate, distance, iou

AREA = [(0, 0), (600, 0), (600, 500), (0, 500)]


def det(x=250):
    return (39, 0.9, (x, 160, x + 90, 420), np.array([1.0, 0.0]))


class Logic(unittest.TestCase):
    def setUp(self):
        self.a = Track(1, "A", AREA, det(), 0)
        self.a.update(0.4, det())

    def test_geometry(self):
        self.assertEqual(distance(AREA, (600, 1)), 0)
        self.assertLess(distance([(0, 0), (8, 0), (0, 8)], (7, 7)), 0)
        self.assertGreater(distance(AREA, (30, 30)), 0)

    def test_iou(self):
        self.assertEqual(iou(det()[2], det()[2]), 1)
        self.assertEqual(iou(det()[2], det(800)[2]), 0)

    def test_exclusive(self):
        b = Track(2, "A", AREA, det(245), 0)
        self.assertEqual(len(associate([self.a, b], [det()])), 1)

    def test_appearance(self):
        d = (*det()[:3], np.array([0.0, 1.0]))
        self.assertFalse(associate([self.a], [d]))

    def test_baseline(self):
        self.assertFalse(associate([self.a], [det(370)], False))
        self.assertTrue(associate([self.a], [det(370)]))

    def test_single_miss(self):
        self.assertIsNone(self.a.update(90))

    def test_one_detection(self):
        a = Track(1, "A", AREA, det(), 0)
        for t in range(10):
            self.assertIsNone(a.update(t))

    def test_jitter(self):
        for t in range(1, 9):
            self.assertIsNone(self.a.update(t, det(555 + t % 3)))

    def test_occlusion(self):
        self.a.update(0.8)
        self.assertEqual(self.a.state, "OCCULTATION")
        self.assertIsNone(self.a.update(1.1, det()))
        self.assertEqual(self.a.state, "PRÉSENT")

    def test_vfr(self):
        for t in [0.47, 0.51, 0.99, 2.399]:
            self.assertIsNone(self.a.update(t))
        self.assertEqual(self.a.update(2.41)[0], "Critique")
        with self.assertRaises(ValueError):
            self.a.update(1)

    def test_unknown(self):
        self.a.update(1)
        self.a.update(3)
        self.assertEqual(self.a.state, "DISPARU")
        self.assertIsNone(self.a.update(10))

    def test_exit(self):
        self.a.update(1, det(800))
        self.assertEqual(self.a.update(1.4, det(800))[0], "Attention")
        self.a.update(2)
        self.a.update(4)
        self.assertEqual(self.a.state, "RETIRÉ")

    def test_repeat(self):
        for t in (1, 9):
            self.a.update(t)
            self.assertEqual(self.a.update(t + 2)[0], "Critique")
            self.assertIsNone(self.a.update(t + 2.2, det()))
            self.assertEqual(self.a.update(t + 3, det())[0], "Info")

    def test_no_objects(self):
        self.assertEqual(advance([], [], 1), [])

    def test_model_missing(self):
        with self.assertRaises(FileNotFoundError):
            Detector(model="absent.onnx")

    def test_camera_failure(self):
        with patch("src.pipeline.cv2.VideoCapture") as cap:
            cap.return_value.isOpened.return_value = False
            with self.assertRaises(ValueError):
                Reader(0)
            cap.return_value.release.assert_called_once()

    def test_bad_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            for data in (b"", b"corrupted"):
                f = Path(tmp) / "input.mp4"
                f.write_bytes(data)
                with self.assertRaises(ValueError):
                    Reader(str(f))

    def test_annotations(self):
        for k in [
            "static",
            "mask",
            "pair",
            "cup",
            "dark",
            "tilt",
            "shake",
            "fast",
            "abrupt",
        ]:
            for t in (0, 4.2, 8.6, 13):
                f, gt = scene(t, k)
                for i, c, (l, u, r, b) in gt:
                    self.assertTrue(0 <= l < r <= 960 and 0 <= u < b <= 540)
                if t == 8.6:
                    self.assertEqual(any(i == 1 for i, c, b in gt), k == "static")


class Integration(unittest.TestCase):
    def test_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = Store(tmp)
            st.save({"zone": "A"})
            st.begin("video", 5)
            st.db.close()
            st = Store(tmp)
            self.assertEqual(st.load()["zone"], "A")
            self.assertEqual(
                st.db.execute("select count(*) from sessions").fetchone()[0], 1
            )
            st.db.close()

    def test_photo_pan(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "new.avi")
            writer = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 10, (600, 400))
            im = cv2.imread("demo/coffee.png")
            for i in range(12):
                writer.write(np.roll(im, 3 * i, axis=1))
            writer.release()
            rd = Reader(p)
            net = Detector(cpu=True)
            for i in range(12):
                f, t, ds = rd.next(net, 640, 0.25, False)
                if not i:
                    a = Track(1, "C", AREA, next(d for d in ds if d[0] == 41), t)
                advance([a], ds, t)
            rd.close()
            self.assertTrue(a.stable and a.shift > 15)

    def test_complete(self):
        net = Detector(cpu=True)
        self.assertEqual(net.device, "CPU")
        with tempfile.TemporaryDirectory() as tmp:
            st = Store(tmp)
            rd = Reader("demo/atelier.mp4")
            ev = Evidence(Path(tmp), st.begin("atelier", 5), 5, (960, 540))
            for i in range(75):
                rd.cap.set(cv2.CAP_PROP_POS_FRAMES, i * 3)
                f, t, ds = rd.next(net, 640, 0.25, False)
                if not i:
                    a = Track(1, "Comptoir", AREA, next(d for d in ds if d[0] == 39), t)
                events = advance([a], ds, t)
                st.log(t, [a])
                stems = [
                    st.event(t, tr, "Bouteille", level, msg)
                    for tr, level, msg in events
                ]
                ev.add(overlay(f, t, {"A": AREA}, ds, [a], net.names), t, stems)
            rd.close()
            ev.close()
            self.assertEqual(
                [r["niveau"] for r in st.search()], ["Info", "Critique", "Attention"]
            )
            r = st.search("Comptoir", level="Critique")[0]
            self.assertEqual(len(st.search(day=r["date"][:10])), 3)
            st.ack(r["id"])
            self.assertEqual(st.search()[1]["acquitte"], 1)
            for p in (ev.path, Path(tmp) / (r["preuve"] + ".mp4")):
                cap = cv2.VideoCapture(str(p))
                self.assertTrue(cap.read()[0])
                self.assertGreater(cap.get(7), 12)
                cap.release()
            self.assertIsNotNone(cv2.imread(str(Path(tmp) / (r["preuve"] + ".jpg"))))
            for ext in ("csv", "json", "pdf"):
                p = Path(tmp) / ("test." + ext)
                st.export(p, st.search())
                self.assertGreater(p.stat().st_size, 100)
            self.assertTrue(p.read_bytes().startswith(b"%PDF"))
            st.db.close()


class SceneTest(unittest.TestCase):
    def test_obstruction(self):
        from src.pipeline import SceneHealth

        self.assertTrue(SceneHealth().check(np.zeros((90, 160, 3), np.uint8), 0))

    def test_motion(self):
        from src.pipeline import SceneHealth

        h = SceneHealth()
        im = np.random.default_rng(12).integers(0, 255, (90, 160, 3), dtype=np.uint8)
        self.assertFalse(h.check(im, 0))
        self.assertTrue(h.check(np.roll(im, 9, axis=1), 0.1))
