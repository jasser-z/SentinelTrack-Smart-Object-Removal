"""Regression tests for edge annotations and changing Qt label heights."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.pipeline import tag


class OverlayTests(unittest.TestCase):
    def test_right_edge_and_overlapping_captions(self):
        frame = np.zeros((900, 506, 3), dtype=np.uint8)
        areas = [(0, 0, 150, 46)]
        for title in ("#1 OCCULTATION", "Plateau", "Personne 88%"):
            tag(frame, title, 490, 32, (255, 225, 80), areas)
            l, t, r, b = areas[-1]
            self.assertTrue(0 <= l < r <= 506 and 0 <= t < b <= 900)
            for x, y, u, v in areas[:-1]:
                self.assertTrue(r <= x or l >= u or b <= y or t >= v)
        self.assertEqual(len(areas), 4)

    @unittest.skipUnless(os.name == "nt", "Native Windows layout")
    def test_sidebar_all_lines_fit(self):
        from src import ui

        app = ui.QApplication.instance() or ui.QApplication([])
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(ui, "Store", lambda: store),
        ):
            from src.storage import Store

            store = Store(Path(d))
            win = ui.Window()
            win.setAttribute(ui.Qt.WA_DontShowOnScreen, True)
            try:
                win.show()
                win.sourceLabel.setText(
                    "7303563.mp4    /    506 × 900    ·    25.0 i/s    ·    11.7 s"
                )
                win.detail.setText(
                    "HORS ZONE   •   Plateau\\n↑ 247 px   ·   Centre (362, 389)\\nVisible 3.2 s   ·   Hors zone 0.2 s".replace(
                        "\\n", "\n"
                    )
                )
                win.alert.setText(
                    "CRITIQUE   /   #1   •   5.80 s\nDisparition après sortie observée"
                )
                win.alert.setStyleSheet("font-size:16px;font-weight:600;color:#ff627b")
                for size in ((1440, 900), (1366, 768), (1280, 720)):
                    win.resize(*size)
                    app.processEvents()
                    for field in (win.alert, win.detail, win.hint, win.sourceLabel):
                        self.assertGreaterEqual(
                            field.height(),
                            field.heightForWidth(field.width()),
                            field.text(),
                        )
                    win.sidebar.ensureWidgetVisible(win.alert)
                    app.processEvents()
                    self.assertTrue(
                        win.sidebar.viewport()
                        .rect()
                        .contains(
                            win.alert.mapTo(
                                win.sidebar.viewport(), win.alert.rect().bottomLeft()
                            )
                        )
                    )
            finally:
                win.close()
