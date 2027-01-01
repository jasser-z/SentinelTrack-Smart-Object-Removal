"""Console Qt locale. L'interface possède SQLite et sérialise les résultats du lecteur."""

import logging
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import psutil
from PySide6.QtCore import QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.detection import Detector
from src.pipeline import SceneHealth, Reader, advance, overlay
from src.storage import ROOT, Evidence, Store
from src.tracking import Track, center, distance

DEMO = Path(__file__).resolve().parents[1] / "demo/atelier.mp4"
STYLE = """
QWidget{background:#0b1220;color:#e5edf9;font:14px 'Segoe UI'}
QWidget#panel,QTableWidget{background:#121f32;border:1px solid #26374c;border-radius:12px}
QLabel,QCheckBox{background:transparent;border:none}
QLabel#objectState{font:600 16px "Segoe UI"}\nQLabel#brand{font:700 25px 'Segoe UI';color:#58e2db}
QLabel#title{font:600 19px 'Segoe UI'}
QLabel#muted{color:#9aaec7;font-size:13px}
QLabel#metric{font:600 21px 'Segoe UI'}
QPushButton,QComboBox,QLineEdit,QDoubleSpinBox{border:1px solid #314660;border-radius:7px;background:#1a2b42;padding:8px 12px}
QPushButton:hover{background:#28476a;border-color:#50ccd3}
QPushButton:checked,QPushButton#primary{background:#53ded4;color:#071d28;font-weight:700}
QPushButton:disabled{color:#7f91ab;background:#162338}
QComboBox,QDoubleSpinBox{padding:6px 5px}
QHeaderView::section{background:#1c3048;color:#b6c9e3;padding:10px;border:none}
QTableWidget{selection-color:#ffffff;selection-background-color:#225782;gridline-color:#263951}
QProgressBar{border:none;background:#26384e;max-height:5px}
QProgressBar::chunk{background:#53ded4}
QToolTip{color:white;background:#17283c}
"""


def label(text="", name=""):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    return w


def button(text, fn, primary=False):
    w = QPushButton(text)
    w.clicked.connect(lambda checked=False: fn())
    if primary:
        w.setObjectName("primary")
    w.setCursor(Qt.PointingHandCursor)
    return w


def line(layout, *widgets):
    row = QHBoxLayout()
    row.setSpacing(9)
    for w in widgets:
        if w is None:
            row.addStretch()
        else:
            row.addWidget(w)
    layout.addLayout(row)
    return row


def panel(layout, weight=0):
    w = QWidget()
    w.setObjectName("panel")
    v = QVBoxLayout(w)
    v.setContentsMargins(16, 14, 16, 14)
    v.setSpacing(11)
    layout.addWidget(w, weight)
    return v


def table(layout, headers):
    v = QTableWidget(0, len(headers))
    v.setHorizontalHeaderLabels(headers)
    v.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    v.horizontalHeader().setStretchLastSection(False)
    v.verticalHeader().hide()
    v.setSelectionBehavior(QAbstractItemView.SelectRows)
    v.setEditTriggers(QAbstractItemView.NoEditTriggers)
    v.setSelectionMode(QAbstractItemView.SingleSelection)
    layout.addWidget(v)
    return v


def populate(v, rows):
    v.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, x in enumerate(row):
            item = QTableWidgetItem(str(x))
            if x in ("Critique", "Info", "Attention"):
                item.setForeground(
                    QColor(
                        {
                            "Critique": "#ff748a",
                            "Info": "#53ded4",
                            "Attention": "#ffbc57",
                        }[x]
                    )
                )
            v.setItem(i, j, item)
        v.setRowHeight(i, 44)


class Plot(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setFixedHeight(46)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#101c2e"))
        p.setPen(QPen(QColor("#46d9d0"), 2))
        m = max([30] + self.values)
        for i, (a, b) in enumerate(zip(self.values, self.values[1:])):
            p.drawLine(
                QPoint(i * self.width() // 59, int(44 - 40 * a / m)),
                QPoint((i + 1) * self.width() // 59, int(44 - 40 * b / m)),
            )
        p.end()


class View(QLabel):
    def __init__(self, owner):
        super().__init__("Ouvrez une vidéo ou lancez le scénario de démonstration.")
        self.owner = owner
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(440, 245)
        self.setStyleSheet("background:#060c15;border-radius:8px;color:#97afc8")
        self.setCursor(Qt.CrossCursor)

    def showframe(self, f):
        h, w = f.shape[:2]
        im = QImage(f.data, w, h, f.strides[0], QImage.Format_BGR888)
        self.setPixmap(
            QPixmap.fromImage(im).scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    def sizeHint(self):
        return self.minimumSize()

    def mousePressEvent(self, e):
        if self.owner.frame is None:
            return
        pm = self.pixmap()
        if not pm:
            return
        h, w = self.owner.frame.shape[:2]
        x = int((e.position().x() - (self.width() - pm.width()) / 2) * w / pm.width())
        y = int(
            (e.position().y() - (self.height() - pm.height()) / 2) * h / pm.height()
        )
        if 0 <= x < w and 0 <= y < h:
            self.owner.pick((x, y))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SentinelTrack • Smart Object Removal")
        self.resize(1440, 860)
        self.store = Store()
        self.cfg = self.store.load()
        self.pool = ThreadPoolExecutor(1)
        self.future = self.reader = self.evidence = self.frame = self.source = None
        self.playing = False
        self.tracks = []
        self.zones = {}
        self.ds = []
        self.points = []
        self.t = 0
        self.nextid = 1
        self.net = Detector()
        self.tabs = []
        self.metrics = []
        w = QWidget()
        self.setCentralWidget(w)
        root = QVBoxLayout(w)
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(14)
        bar = line(root, label("◈  SentinelTrack", "brand"), None)
        self.pages = QStackedWidget()
        for i, name in enumerate(
            ["Surveillance", "Incidents", "Statistiques", "Paramètres"]
        ):
            b = button(name, lambda n=i: self.go(n))
            b.setCheckable(True)
            bar.addWidget(b)
            self.tabs.append(b)
            self.pages.addWidget(QWidget())
        bar.addStretch()
        self.device = label(self.net.device + "   /   YOLO11n", "muted")
        bar.addWidget(self.device)
        bar.addWidget(button("Plein écran", self.full))
        root.addWidget(self.pages, 1)
        self.status = label(
            "Prêt   •   Traitement local   /   Aucune transmission réseau", "muted"
        )
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.build_settings()
        self.build_live()
        self.build_history()
        self.build_stats()
        self.go(0)
        self.theme()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(10)
        self.due = 0
        self.lastwall = 0
        self.shortcut = QShortcut(QKeySequence("F11"), self)
        self.shortcut.activated.connect(self.full)
        self.esc = QShortcut(QKeySequence("Esc"), self)
        self.esc.activated.connect(self.showNormal)

    def page(self, i):
        v = QVBoxLayout(self.pages.widget(i))
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        return v

    def full(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def go(self, i):
        for j, b in enumerate(self.tabs):
            b.setChecked(j == i)
        self.pages.setCurrentIndex(i)
        if i == 1:
            self.refresh()
        if i == 2:
            self.stats()

    def theme(self):
        s = STYLE
        if self.light.isChecked():
            for a, b in zip(
                [
                    "#0b1220",
                    "#e5edf9",
                    "#121f32",
                    "#1a2b42",
                    "#9aaec7",
                    "#58e2db",
                    "#1c3048",
                    "#b6c9e3",
                    "#28476a",
                    "#225782",
                ],
                [
                    "#eef4fa",
                    "#132539",
                    "#ffffff",
                    "#dfebf8",
                    "#405771",
                    "#006a70",
                    "#dae6f6",
                    "#19384a",
                    "#c8def0",
                    "#426c89",
                ],
            ):
                s = s.replace(a, b)
        self.setStyleSheet(s)
        # Reserve enough height before the first change of state or selected object.
        for field, lines in ((self.detail, 4), (self.alert, 3), (self.hint, 2)):
            field.ensurePolished()
            field.setMinimumHeight(lines * field.fontMetrics().lineSpacing() + 8)

    def build_settings(self):
        v = self.page(3)
        v.addWidget(label("Réglages de la surveillance", "title"))
        form = QFormLayout()
        form.setVerticalSpacing(14)
        v.addLayout(form)
        self.size = QComboBox()
        self.size.addItems(["640", "512", "416", "320"])
        self.size.setCurrentText(self.cfg.get("size", "640"))
        self.mode = QComboBox()
        self.mode.addItems(["Hybride • position et apparence", "Référence • IoU"])
        self.mode.setCurrentIndex(self.cfg.get("mode", 0))
        self.score = QDoubleSpinBox()
        self.score.setRange(0.05, 0.95)
        self.score.setSingleStep(0.05)
        self.score.setValue(self.cfg.get("score", 0.25))
        self.sound = QCheckBox("Signal sonore local")
        self.sound.setChecked(self.cfg.get("sound", True))
        self.blur = QCheckBox(
            "Flouter les visages de face avant analyse et enregistrement (détection imparfaite)"
        )
        self.blur.setChecked(self.cfg.get("blur", False))
        self.light = QCheckBox("Thème clair")
        self.light.setChecked(self.cfg.get("light", False))
        self.light.toggled.connect(self.theme)
        for name, w in [
            ("Résolution réseau", self.size),
            ("Association", self.mode),
            ("Confiance minimale", self.score),
            ("Confidentialité", self.blur),
            ("Notifications", self.sound),
            ("Affichage", self.light),
        ]:
            form.addRow(name, w)
        v.addWidget(label("Classes disponibles • YOLO11n / COCO", "title"))
        names = label(
            " · ".join(self.net.names.values())
            + "\nLes autres catégories ne sont pas prises en charge."
        )
        names.setWordWrap(True)
        v.addWidget(names)
        v.addWidget(
            label(
                "Les paramètres sont sauvegardés à la fermeture. Le floutage prend effet à la prochaine image.\nLes vidéos et les preuves restent dans le dossier local data. Supprimez-les après usage.",
                "muted",
            )
        )
        v.addStretch()
        v.addWidget(
            label(
                "SentinelTrack   /   Sujet 4.2.1   •   Python, OpenCV, ONNX Runtime, Qt   •   AGPL-3.0",
                "muted",
            )
        )

    def build_live(self):
        v = self.page(0)
        self.sourceLabel = label("Aucune source", "title")
        self.sourceLabel.setWordWrap(True)
        self.sourceLabel.setMinimumWidth(380)
        self.sourceLabel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        line(
            v,
            self.sourceLabel,
            button("Ouvrir une vidéo", self.browse, True),
            button("Caméra", lambda: self.load(0)),
            button("Démo", lambda: self.load(str(DEMO))),
        )
        row = QHBoxLayout()
        v.addLayout(row)
        for name in [
            "Surveillés",
            "Présents en zone",
            "Disparus",
            "Alertes ouvertes",
            "Débit",
            "Inférence",
            "Temps vidéo",
        ]:
            p = panel(row, 1)
            p.setSpacing(1)
            p.setContentsMargins(12, 7, 12, 7)
            p.addWidget(label(name, "muted"))
            m = label("—", "metric")
            self.metrics.append(m)
            p.addWidget(m)
        body = QHBoxLayout()
        v.addLayout(body, 1)
        left = panel(body, 1)
        self.view = View(self)
        left.addWidget(self.view, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        left.addWidget(self.progress)
        self.play = button("▶  Démarrer", self.toggle, True)
        line(
            left,
            self.play,
            button("Arrêter", self.stop),
            button("Réinitialiser", self.reset),
            None,
            button("Exporter la vidéo", self.video),
        )
        self.sidebar = QScrollArea()
        self.sidebar.setWidgetResizable(True)
        self.sidebar.setFixedWidth(398)
        self.sidebar.setFrameShape(QScrollArea.NoFrame)
        self.sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container = QWidget()
        container.setObjectName("panel")
        side = QVBoxLayout(container)
        side.setContentsMargins(15, 12, 15, 12)
        side.setSpacing(8)
        side.setSizeConstraint(QVBoxLayout.SetMinAndMaxSize)
        self.sidebar.setWidget(container)
        body.addWidget(self.sidebar)
        line(
            side,
            label("Zones de surveillance", "title"),
            None,
            button("+ Zone", self.newzone),
        )
        self.zone = QComboBox()
        self.zone.setMinimumWidth(153)
        self.zone.currentTextChanged.connect(self.zonechange)
        self.name = QLineEdit()
        self.name.setMaxLength(25)
        self.name.setPlaceholderText("Nom de zone")
        line(side, self.zone, self.name)
        self.shape = QComboBox()
        self.shape.setMinimumWidth(144)
        self.shape.addItems(["Rectangle", "Polygone", "Sélection"])
        self.shape.setCurrentIndex(2)
        self.shape.currentIndexChanged.connect(self.drawmode)
        line(
            side,
            self.shape,
            button("Valider", self.validate),
            button("Retirer", self.deletezone),
        )
        self.timeout = QDoubleSpinBox()
        self.timeout.setRange(0.5, 60)
        self.timeout.setSuffix(" s")
        self.timeout.setValue(2)
        self.grace = QDoubleSpinBox()
        self.grace.setRange(0.1, 20)
        self.grace.setValue(1)
        self.grace.setSuffix(" s")
        line(
            side,
            label("Absence", "muted"),
            self.timeout,
            label("Grâce", "muted"),
            self.grace,
        )
        self.hint = label(
            "+ Zone puis deux coins ou les sommets. Validez et cliquez sur un objet détecté.",
            "muted",
        )
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(42)
        side.addWidget(self.hint)
        line(
            side,
            label("Objets protégés", "title"),
            None,
            button("Libérer", self.unwatch),
        )
        self.objects = QComboBox()
        self.objects.currentIndexChanged.connect(lambda: self.indicators())
        side.addWidget(self.objects)
        self.detail = label("Aucun objet sélectionné", "objectState")
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(84)
        side.addWidget(self.detail)
        side.addStretch()
        self.alert = label("En attente de surveillance")
        self.alert.setWordWrap(True)
        self.alert.setMinimumHeight(66)
        side.addWidget(self.alert)
        self.perf = label("Débit • images par seconde", "muted")
        side.addWidget(self.perf)
        self.plot = Plot()
        side.addWidget(self.plot)
        self.rules = {}

    def build_history(self):
        v = self.page(1)
        v.addWidget(label("Historique des incidents", "title"))
        self.query = QLineEdit()
        self.query.setPlaceholderText("Classe, zone, objet ou description")
        self.day = QLineEdit()
        self.day.setPlaceholderText("AAAA-MM-JJ")
        self.level = QComboBox()
        self.level.addItems(["Tous les niveaux", "Critique", "Attention", "Info"])
        for w in [self.query, self.day]:
            w.textChanged.connect(self.refresh)
        self.level.currentIndexChanged.connect(self.refresh)
        line(v, self.query, self.day, self.level, button("Actualiser", self.refresh))
        self.grid = table(
            v,
            [
                "N°",
                "Session",
                "Date locale",
                "Vidéo",
                "Niveau",
                "Objet",
                "Zone",
                "Position",
                "Acquitté",
                "Événement",
            ],
        )
        line(
            v,
            button("Acquitter", self.ack),
            button("Capture", lambda: self.proof(".jpg")),
            button("Extrait", lambda: self.proof(".mp4")),
            None,
            *[
                button(
                    "Exporter " + x.upper(), lambda ext=x: self.export(ext), x == "pdf"
                )
                for x in ["csv", "json", "pdf"]
            ],
        )

    def build_stats(self):
        v = self.page(2)
        line(
            v,
            label("Comparaison des sessions", "title"),
            None,
            button("Actualiser", self.stats),
        )
        self.sessions = table(
            v,
            [
                "Session",
                "Date locale",
                "Durée",
                "Objets",
                "Sorties",
                "Critiques",
                "Retours",
                "Source",
            ],
        )
        self.sessions.itemSelectionChanged.connect(self.heat)
        v.addWidget(
            label("Densité des centres observés   /   session sélectionnée", "title")
        )
        self.map = label()
        self.map.setAlignment(Qt.AlignCenter)
        self.map.setMinimumHeight(170)
        v.addWidget(self.map)

    def stats(self):
        self.store.db.commit()
        rows = self.store.db.execute(
            """SELECT s.id,s.date,round(s.duration,2),(select count(distinct objet) from positions where session=s.id),sum(niveau='Attention'),sum(niveau='Critique'),sum(niveau='Info'),source FROM sessions s LEFT JOIN events e ON e.session=s.id GROUP BY s.id ORDER BY s.id DESC"""
        ).fetchall()
        populate(self.sessions, [[x or 0 for x in r] for r in rows])
        if rows:
            self.sessions.selectRow(0)
            self.heat()

    def heat(self):
        i = self.sessions.currentRow()
        if i < 0 or not self.sessions.item(i, 0):
            return
        pts = self.store.db.execute(
            "SELECT x,y FROM positions WHERE session=? AND score>0",
            (self.sessions.item(i, 0).text(),),
        ).fetchall()
        a = np.zeros((450, 640), np.float32)
        for x, y in pts:
            a[min(449, y // 2), min(639, x // 2)] += 1
        a = cv2.GaussianBlur(np.log1p(a), (0, 0), 7)
        f = cv2.applyColorMap(
            cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype("uint8"),
            cv2.COLORMAP_INFERNO,
        )
        self.map.setPixmap(
            QPixmap.fromImage(
                QImage(f.data, 640, 450, 1920, QImage.Format_BGR888)
            ).scaledToHeight(220)
        )

    def refresh(self, *args):
        self.rows = self.store.search(
            self.query.text(),
            self.day.text(),
            self.level.currentText() if self.level.currentIndex() else "",
        )
        populate(
            self.grid,
            [
                [
                    r["id"],
                    r["session"],
                    r["date"][:19].replace("T", " "),
                    f"{r['t']:.2f} s",
                    r["niveau"],
                    f"#{r['objet']} {r['classe']}",
                    r["zone"],
                    f"{r['x']}, {r['y']}",
                    "Oui" if r["acquitte"] else "Non",
                    r["description"],
                ]
                for r in self.rows
            ],
        )
        if self.rows:
            self.grid.selectRow(0)

    def ack(self):
        if self.grid.currentRow() >= 0:
            self.store.ack(self.rows[self.grid.currentRow()]["id"])
            self.refresh()
            self.indicators()

    def proof(self, ext):
        if self.grid.currentRow() < 0:
            return
        path = ROOT / (self.rows[self.grid.currentRow()]["preuve"] + ext)
        if ext == ".mp4" and self.evidence and self.evidence.clips:
            self.status.setText("Arrêtez la session ou attendez la fin des extraits.")
            return
        if path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        else:
            self.status.setText("Preuve indisponible")

    def export(self, ext):
        if not self.rows:
            self.status.setText("Aucun incident à exporter")
            return
        path = ROOT / ("incidents_" + time.strftime("%Y%m%d_%H%M%S") + "." + ext)
        self.store.export(path, self.rows)
        self.status.setText("Rapport enregistré   •   data / " + path.name)

    def video(self):
        if self.evidence:
            self.status.setText("Arrêtez la surveillance pour finaliser la vidéo.")
            return
        if not hasattr(self, "video_path"):
            self.status.setText("Aucune vidéo finalisée")
            return
        path = QFileDialog.getSaveFileName(
            self, "Vidéo annotée", "surveillance.mp4", "MP4 (*.mp4)"
        )[0]
        if path and Path(path).resolve() != self.video_path.resolve():
            shutil.copyfile(self.video_path, path)

    def browse(self):
        path = QFileDialog.getOpenFileName(
            self,
            "Ouvrir une vidéo",
            "",
            "Vidéo (*.avi *.mp4 *.mov *.mkv *.webm *.m4v);;Tous (*)",
        )[0]
        if path:
            self.load(path)

    def reset(self):
        if self.source is not None:
            self.load(self.source)

    def load(self, source):
        self.stop()
        if hasattr(self, "paused"):
            del self.paused
        self.health = SceneHealth()
        self.source = source
        self.frame = None
        self.view.clear()
        self.ds = []
        self.tracks = []
        self.objects.clear()
        self.nextid = 1
        self.plot.values = []
        self.t = 0
        self.lastwall = 0
        self.points = []
        self.shape.setCurrentIndex(2)
        self.alert.setText("En attente de surveillance")
        self.alert.setStyleSheet("")
        self.sourceLabel.setText("Ouverture…")
        self.status.setText("Lecture de la première image…")
        self.future = self.pool.submit(
            self.openreader,
            source,
            int(self.size.currentText()),
            self.score.value(),
            self.blur.isChecked(),
        )

    def openreader(self, source, *args):
        reader = Reader(source)
        try:
            return reader, reader.next(self.net, *args)
        except Exception:
            reader.close()
            raise

    def stop(self):
        self.playing = False
        if self.future:
            try:
                result = self.future.result()
                if self.reader is None and result:
                    result[0].close()
            except Exception:
                logging.exception("Arrêt de la source")
            self.future = None
        if self.reader:
            self.reader.close()
            self.reader = None
        if self.evidence:
            self.video_path = self.evidence.path
            self.evidence.close()
            self.evidence = None
            self.store.db.commit()
            self.status.setText(
                "Session terminée   •   Vidéo annotée et preuves disponibles dans data"
            )
        self.play.setText("▶  Démarrer")

    def toggle(self):
        if not self.reader:
            if self.source is not None:
                self.reset()
            else:
                self.browse()
            return
        self.playing = not self.playing
        self.play.setText("Ⅱ  Pause" if self.playing else "▶  Reprendre")
        if self.playing:
            if self.reader.live and hasattr(self, "paused"):
                self.reader.start += time.monotonic() - self.paused
                del self.paused
            self.due = 0
            self.lastwall = 0
        else:
            self.paused = time.monotonic()
        self.draw()

    def poll(self):
        try:
            if self.future and self.future.done():
                future, self.future = self.future, None
                result = future.result()
                if self.reader is None:
                    self.reader, result = result
                    self.frame, self.t, self.ds = result
                    if self.reader.live:
                        self.paused = time.monotonic()
                    h, w = self.frame.shape[:2]
                    self.key = f"{w}x{h}"
                    self.zones, self.rules = self.cfg.get("layouts", {}).get(
                        self.key, [{}, {}]
                    )
                    self.sync()
                    self.sourceLabel.setText(
                        ("Caméra" if self.reader.live else Path(self.source).name[:30])
                        + f"    /    {w} × {h}    ·    {self.reader.fps:.1f} i/s"
                        + (
                            ""
                            if self.reader.live
                            else f"    ·    {self.reader.length:.1f} s"
                        )
                    )
                    sid = self.store.begin(self.source, self.reader.fps)
                    self.evidence = Evidence(ROOT, sid, self.reader.fps, (w, h))
                    self.status.setText(
                        "Image en pause   •   Définissez une zone et cliquez sur le bien à protéger."
                    )
                if result is None:
                    self.stop()
                    return
                self.process(*result)
            if self.playing and not self.future and time.monotonic() >= self.due:
                self.due = time.monotonic() + 1 / self.reader.fps
                self.future = self.pool.submit(
                    self.reader.next,
                    self.net,
                    int(self.size.currentText()),
                    self.score.value(),
                    self.blur.isChecked(),
                )
        except Exception as exc:
            logging.exception("Lecture")
            self.stop()
            self.status.setText("Erreur de lecture   •   " + str(exc)[:135])

    def process(self, f, t, ds):
        self.frame, self.t, self.ds = f, t, ds
        events = advance(self.tracks, ds, t, self.mode.currentIndex() == 0)
        self.store.log(t, self.tracks)
        stems = []
        for a, level, msg in events:
            stems.append(self.store.event(t, a, self.net.names[a.cls], level, msg))
            self.alert.setText(f"{level.upper()}   /   #{a.id}   •   {t:.2f} s\n" + msg)
            self.alert.setStyleSheet(
                "font-size:16px;font-weight:600;color:"
                + {"Critique": "#ff627b", "Attention": "#ffb956", "Info": "#37cf9d"}[
                    level
                ]
            )
            if self.sound.isChecked() and level != "Info":
                QApplication.beep()
        image = self.draw()
        self.evidence.add(image, t, stems)
        now = time.monotonic()
        if self.lastwall and self.playing:
            self.plot.values = (
                self.plot.values + [1 / max(0.001, now - self.lastwall)]
            )[-60:]
            self.plot.update()
        self.lastwall = now
        self.progress.setValue(
            int(1000 * t / max(0.01, self.reader.length)) if not self.reader.live else 0
        )
        self.indicators()
        if self.playing:
            self.status.setText(
                f"Session {self.store.session}    •    Enregistrement local    /    {len(ds)} détection(s)    /    {len(self.zones)} zone(s)"
            )

        warning = self.health.check(f, t)
        if warning:
            self.status.setText(warning)

    def indicators(self):
        active = self.store.db.execute(
            "SELECT count(*) FROM events WHERE acquitte=0 AND niveau!='Info'"
        ).fetchone()[0]
        fps = np.mean(self.plot.values[-15:]) if self.plot.values else 0
        for m, x in zip(
            self.metrics,
            [
                len(self.tracks),
                sum(
                    a.stable and not a.misses and not a.outside and not a.alarm
                    for a in self.tracks
                ),
                sum(a.alarm for a in self.tracks),
                active,
                f"{fps:.1f} i/s",
                f"{self.net.ms:.0f} ms",
                f"{self.t:.1f} s",
            ],
        ):
            m.setText(str(x))
        self.device.setText(self.net.device + "   /   YOLO11n")
        self.perf.setText(
            f"Débit   •   CPU {psutil.cpu_percent():.0f} %   /   RAM {psutil.virtual_memory().percent:.0f} %"
        )
        i = self.objects.currentIndex()
        if 0 <= i < len(self.tracks):
            a = self.tracks[i]
            self.detail.setText(
                f"{a.state}   •   {a.zone}\n{a.direction}  {a.shift} px   ·   Centre {a.pos}\nVisible {a.seen:.1f} s   ·   Hors zone {a.away:.1f} s"
            )
        else:
            self.detail.setText("Aucun objet sélectionné")

    def draw(self):
        if self.frame is not None:
            image = overlay(
                self.frame,
                self.t,
                self.zones,
                [] if self.playing and self.tracks else self.ds,
                self.tracks,
                self.net.names,
                self.points,
            )
            self.view.showframe(image)
            return image

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "view"):
            QTimer.singleShot(0, self.draw)

    def persist(self):
        self.cfg.update(
            size=self.size.currentText(),
            mode=self.mode.currentIndex(),
            blur=self.blur.isChecked(),
            sound=self.sound.isChecked(),
            light=self.light.isChecked(),
            score=self.score.value(),
        )
        if hasattr(self, "key"):
            self.cfg.setdefault("layouts", {})[self.key] = [self.zones, self.rules]
        self.store.save(self.cfg)

    def sync(self, key=""):
        self.zone.clear()
        self.zone.addItems(list(self.zones))
        self.zone.setCurrentText(key)
        self.zonechange(self.zone.currentText())

    def zonechange(self, key):
        self.name.setText(key)
        self.zone.setToolTip(key)
        timeout, grace = self.rules.get(key, [2, 1])
        self.timeout.setValue(timeout)
        self.grace.setValue(grace)

    def newzone(self):
        if self.playing:
            self.toggle()
        self.zone.setCurrentIndex(-1)
        self.name.setText(f"Zone {len(self.zones) + 1}")
        self.shape.setCurrentIndex(0)
        self.drawmode()

    def drawmode(self, *args):
        self.points = []
        self.draw()
        self.hint.setText(
            [
                "Cliquez sur deux coins opposés, puis validez.",
                "Cliquez sur les sommets dans l’ordre, puis validez.",
                "Cliquez sur un objet détecté dans la zone active.",
            ][self.shape.currentIndex()]
        )

    def deletezone(self):
        k = self.zone.currentText()
        if any(a.zone == k for a in self.tracks):
            self.status.setText("Libérez d’abord les objets de la zone.")
            return
        self.zones.pop(k, None)
        self.rules.pop(k, None)
        self.sync()
        self.persist()
        self.draw()

    def validate(self):
        k = self.name.text().strip()
        old = self.zone.currentText()
        if not k or (k != old and k in self.zones):
            self.status.setText("Choisissez un nom unique")
            return
        pts = self.points if self.shape.currentIndex() != 2 else self.zones.get(old, [])
        if self.shape.currentIndex() == 0 and len(pts) == 2:
            (a, b), (x, y) = pts
            l, r = sorted([a, x])
            u, d = sorted([b, y])
            pts = [(l, u), (r, u), (r, d), (l, d)]
        if len(pts) < 3 or abs(cv2.contourArea(np.array(pts, np.int32))) < 100:
            self.status.setText("Zone incomplète ou trop petite")
            return
        if self.timeout.value() < self.grace.value():
            self.status.setText("Le délai d’absence doit couvrir la grâce.")
            return
        if old != k:
            self.zones.pop(old, None)
            self.rules.pop(old, None)
        self.zones[k] = pts
        self.rules[k] = [self.timeout.value(), self.grace.value()]
        for a in self.tracks:
            if a.zone == old:
                a.zone = k
                a.polygon = pts
                a.timeout, a.grace = self.rules[k]
        self.sync(k)
        for i, a in enumerate(self.tracks):
            self.objects.setItemText(
                i, f"#{a.id}   {self.net.names[a.cls]}   /   {a.zone}"
            )
        self.shape.setCurrentIndex(2)
        self.persist()
        self.draw()
        self.status.setText("Zone enregistrée   •   " + k)

    def pick(self, p):
        if self.shape.currentIndex() != 2:
            if self.shape.currentIndex() == 0 and len(self.points) == 2:
                self.points = []
            self.points.append(p)
            self.draw()
            return
        k = self.zone.currentText()
        if not k:
            self.status.setText("Créez une zone avec le bouton + Zone")
            return
        for d in sorted(
            self.ds, key=lambda d: np.linalg.norm(np.subtract(center(d[2]), p))
        ):
            l, u, r, b = d[2]
            if (
                l <= p[0] <= r
                and u <= p[1] <= b
                and distance(self.zones[k], center(d[2])) >= 0
            ):
                if any(a.box == d[2] for a in self.tracks):
                    self.status.setText("Objet déjà protégé")
                    return
                a = Track(self.nextid, k, self.zones[k], d, self.t, *self.rules[k])
                self.nextid += 1
                self.tracks.append(a)
                self.objects.addItem(f"#{a.id}   {self.net.names[a.cls]}   /   {k}")
                self.objects.setCurrentIndex(len(self.tracks) - 1)
                self.draw()
                self.indicators()
                self.status.setText(
                    "Objet enregistré   •   Démarrez la lecture pour confirmer sa présence."
                )
                return
        self.status.setText(
            "Aucune détection admissible ici. Vérifiez la zone, la classe ou le seuil."
        )

    def unwatch(self):
        i = self.objects.currentIndex()
        if i >= 0:
            self.tracks.pop(i)
            self.objects.removeItem(i)
            self.draw()
            self.indicators()

    def closeEvent(self, e):
        self.timer.stop()
        self.stop()
        self.persist()
        self.pool.shutdown()
        self.store.db.close()
        e.accept()


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(
        filename=ROOT / "application.log",
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
    )
    app = QApplication(sys.argv)
    try:
        win = Window()
    except Exception as exc:
        logging.exception("Initialisation")
        QMessageBox.critical(None, "SentinelTrack", str(exc))
        return 1
    win.show()
    if "--demo" in sys.argv:
        win.load(str(DEMO))
    if "--smoke" in sys.argv:
        QTimer.singleShot(3500, win.close)
    return app.exec()
