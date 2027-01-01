"""Conservation locale des sessions, observations et éléments de preuve."""

import csv
import datetime
import json
import os
import sqlite3
from collections import deque
from pathlib import Path

import cv2
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(os.getenv("SENTINEL_DATA", "data"))


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class Store:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(self.root / "journal.db")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY,date TEXT,source TEXT,fps REAL,duration REAL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS positions(session INTEGER,t REAL,objet INTEGER,x INTEGER,y INTEGER,etat TEXT,score REAL);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,session INTEGER,date TEXT,t REAL,niveau TEXT,objet INTEGER,classe TEXT,zone TEXT,x INTEGER,y INTEGER,description TEXT,preuve TEXT,acquitte INTEGER DEFAULT 0);
        """)
        self.config = self.root / "config.json"

    def save(self, config: dict):
        temp = self.config.with_suffix(".tmp")
        temp.write_text(json.dumps(config, ensure_ascii=False), encoding="utf8")
        temp.replace(self.config)

    def load(self) -> dict:
        try:
            return json.loads(self.config.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return {}

    def begin(self, source, fps):
        with self.db:
            self.session = self.db.execute(
                "INSERT INTO sessions(date,source,fps) VALUES(?,?,?)",
                (now(), Path(str(source)).name, fps),
            ).lastrowid
        return self.session

    def log(self, t, tracks):
        self.db.executemany(
            "INSERT INTO positions VALUES(?,?,?,?,?,?,?)",
            [
                (self.session, t, a.id, *a.pos, a.state, 0 if a.misses else a.conf)
                for a in tracks
            ],
        )
        self.db.execute("UPDATE sessions SET duration=? WHERE id=?", (t, self.session))

    def event(self, t, a, name, level, message):
        stem = f"S{self.session}_O{a.id}_{round(t * 1000)}"
        with self.db:
            self.db.execute(
                "INSERT INTO events VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,0)",
                (
                    self.session,
                    now(),
                    t,
                    level,
                    a.id,
                    name,
                    a.zone,
                    *a.pos,
                    message,
                    stem,
                ),
            )
        return stem

    def search(self, q="", day="", level=""):
        return [
            dict(r)
            for r in self.db.execute(
                """SELECT * FROM events WHERE
        (classe||' '||zone||' '||description||' '||objet) LIKE ? AND date LIKE ? AND niveau LIKE ? ORDER BY id DESC""",
                ("%" + q + "%", day + "%", level or "%"),
            )
        ]

    def ack(self, i):
        with self.db:
            self.db.execute("UPDATE events SET acquitte=1 WHERE id=?", (i,))

    def export(self, path, rows):
        path = Path(path)
        if path.suffix == ".json":
            path.write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8"
            )
        elif path.suffix == ".csv":
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                if rows:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
                    w.writeheader()
                    for row in rows:
                        w.writerow(
                            {
                                k: (
                                    "'" + v
                                    if isinstance(v, str)
                                    and v.startswith(("=", "+", "-", "@"))
                                    else v
                                )
                                for k, v in row.items()
                            }
                        )
        else:
            pdf = Canvas(str(path), pagesize=(595, 842))
            for i, r in enumerate(rows):
                pdf.setFillColorRGB(0.04, 0.11, 0.19)
                pdf.rect(0, 720, 595, 122, fill=1, stroke=0)
                pdf.setFillColorRGB(0.27, 0.86, 0.83)
                pdf.setFont("Helvetica-Bold", 12)
                pdf.drawString(40, 797, "SENTINELTRACK    /    JOURNAL LOCAL")
                pdf.setFillColorRGB(1, 1, 1)
                pdf.setFont("Helvetica-Bold", 22)
                pdf.drawString(40, 751, f"Incident {r['id']}   /   {r['niveau']}")
                pdf.setFillColorRGB(0.07, 0.17, 0.26)
                pdf.setFont("Helvetica", 13)
                for j, line in enumerate(
                    [
                        r["description"],
                        f"Session {r['session']}   |   {r['date']}   |   Vidéo {r['t']:.2f} s",
                        f"Objet {r['objet']} : {r['classe']}   |   Zone : {r['zone']}",
                        f"Dernier centre ({r['x']}, {r['y']})   |   Acquitté : "
                        + ("oui" if r["acquitte"] else "non"),
                    ]
                ):
                    pdf.drawString(40, 677 - 30 * j, line)
                photo = self.root / (r["preuve"] + ".jpg")
                if photo.exists():
                    pdf.drawImage(
                        str(photo), 40, 212, 515, 335, preserveAspectRatio=True
                    )
                pdf.drawString(
                    40, 150, "Une disparition nécessite une vérification humaine."
                )
                pdf.drawString(40, 120, "Preuve locale : " + r["preuve"] + ".mp4")
                pdf.drawRightString(550, 45, f"{i + 1} / {len(rows)}")
                pdf.showPage()
            pdf.save()


class Evidence:
    def __init__(self, root, sid, fps, size):
        self.root = root
        self.fps = fps
        self.size = size
        self.recent = deque(maxlen=max(2, min(120, int(fps * 2))))
        self.clips = []
        self.path = root / f"session_{sid}.mp4"
        self.out = self.writer(self.path)

    def writer(self, path):
        v = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size
        )
        if not v.isOpened():
            raise OSError("Encodage MP4 indisponible")
        return v

    def add(self, frame, t, stems):
        self.out.write(frame)
        for stem in stems:
            if not cv2.imwrite(str(self.root / (stem + ".jpg")), frame):
                raise OSError("Capture impossible")
            v = self.writer(self.root / (stem + ".mp4"))
            for _, image in self.recent:
                v.write(cv2.imdecode(image, 1))
            self.clips.append((t + 2, v))
        for end, v in self.clips:
            v.write(frame)
            if t >= end:
                v.release()
        self.clips = [(end, v) for end, v in self.clips if end > t]
        self.recent.append((t, cv2.imencode(".jpg", frame, [1, 85])[1]))
        while self.recent and t - self.recent[0][0] > 2:
            self.recent.popleft()

    def close(self):
        for _, v in self.clips:
            v.release()
        self.clips.clear()
        self.out.release()
