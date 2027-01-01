"""Évaluation déterministe des profils, sans ajustement sur la vidéo de soutenance."""

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import psutil

from experiments.scenes import scene
from src.detection import Detector
from src.tracking import Track, associate, iou

CASES = "static mask abrupt fast dark tilt shake pair cup".split()
OUT = Path(os.getenv("BENCH", "results"))
OUT.mkdir(exist_ok=True)


def run():
    net = Detector()
    proc = psutil.Process()
    proc.cpu_percent()
    records = []
    raw = open(OUT / "observations.jsonl", "w")
    for size in (640, 416):
        net.detect(scene(0)[0], size)
        for case in CASES:
            frames = []
            for j in range(75):
                t = j / 5
                im, gt = scene(t, case)
                ds = [d for d in net.detect(im, size, 0.1) if d[0] in (39, 41)]
                raw.write(
                    json.dumps([case, size, t, gt, [d[:3] for d in ds], net.ms]) + "\n"
                )
                frames.append((t, gt, ds, net.ms))
            cpu = proc.cpu_percent() / psutil.cpu_count()
            for profile, hybrid, threshold, timeout, grace in [
                ("IoU", False, 0.25, 2, 1),
                ("Hybride", True, 0.25, 2, 1),
                ("Strict", True, 0.65, 2, 1),
                ("Court", True, 0.25, 0.65, 0.4),
                ("Tolérant", True, 0.25, 3.8, 3),
            ]:
                tp = fp = fn = good = total = switch = frag = 0
                overlaps = []
                tracks = []
                events = []
                previous = {}
                lost = set()
                times = []
                history = []
                for t, gt, ds, ms in frames:
                    start = time.perf_counter()
                    ds = [d for d in ds if d[1] >= threshold]
                    ids = {}
                    for i, k, b in gt:
                        total += 1
                        val, d = max(
                            (
                                (iou(b, d[2]), d)
                                for d in ds
                                if d[0] == k and id(d) not in ids
                            ),
                            key=lambda x: x[0],
                            default=(0, None),
                        )
                        if val < 0.5:
                            fn += 1
                            continue
                        tp += 1
                        ids[id(d)] = i
                        overlaps.append(val)
                        if t == 0:
                            tracks.append(
                                Track(
                                    i,
                                    "A",
                                    [(20, 30), (610, 30), (610, 530), (20, 530)],
                                    d,
                                    0,
                                    timeout,
                                    grace,
                                )
                            )
                    fp += len(ds) - len(ids)
                    matches = associate(tracks, ds, hybrid)
                    for tr in tracks:
                        d = matches.get(tr.id)
                        who = ids.get(id(d))
                        if who == tr.id:
                            good += 1
                        if who:
                            if who in previous and previous[who] != tr.id:
                                switch += 1
                            if who in lost:
                                frag += 1
                                lost.remove(who)
                            previous[who] = tr.id
                        event = tr.update(t, d)
                        if event:
                            events.append((tr.id, t, *event))
                        if size == 640 and profile == "Hybride":
                            history.append([t, tr.id, *tr.pos, tr.state])
                    for i, _, _ in gt:
                        if i in previous and not any(
                            ids.get(id(d)) == i for d in matches.values()
                        ):
                            lost.add(i)
                    times.append(ms + 1000 * (time.perf_counter() - start))
                if history:
                    (OUT / (case + ".json")).write_text(json.dumps(history))
                positives = int(case not in ("static", "mask"))
                alerts = [(i, t) for i, t, s, _ in events if s == "Critique"]
                valid = [
                    t for i, t in alerts if i == 1 and positives and 8.5 <= t <= 12.5
                ]
                hit = int(bool(valid))
                records.append(
                    dict(
                        case=case,
                        size=size,
                        profile=profile,
                        score=threshold,
                        timeout=timeout,
                        grace=grace,
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        iou_sum=sum(overlaps),
                        correct=good,
                        visible=total,
                        switch=switch,
                        frag=frag,
                        TP=hit,
                        FP=len(alerts) - hit,
                        FN=positives - hit,
                        TN=int(not positives and not alerts),
                        delay=min(valid) - 8.5 if hit else "",
                        ms=np.mean(times),
                        p95=np.percentile(times, 95),
                        cpu=cpu,
                        ram=proc.memory_info().rss // 1048576,
                        events=json.dumps(events),
                    )
                )
            print(size, case, flush=True)
    raw.close()
    with open(OUT / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = []
    for size in (640, 416):
        for p in dict.fromkeys(r["profile"] for r in records):
            rs = [r for r in records if r["size"] == size and r["profile"] == p]

            def count(k):
                return sum(r[k] for r in rs)

            a, b, c = [count(k) for k in ("TP", "FP", "FN")]
            d, e, g = [count(k) for k in ("tp", "fp", "fn")]
            delays = [r["delay"] for r in rs if r["delay"] != ""]
            summary.append(
                dict(
                    device=net.device,
                    size=size,
                    profile=p,
                    TP=a,
                    FP=b,
                    FN=c,
                    TN=count("TN"),
                    F1=2 * a / max(1, 2 * a + b + c),
                    precision=d / max(1, d + e),
                    recall=d / (d + g),
                    iou=count("iou_sum") / max(1, d),
                    continuity=count("correct") / count("visible"),
                    switch=count("switch"),
                    frag=count("frag"),
                    delay=np.mean(delays) if delays else None,
                    fps=9000 / count("ms"),
                    ms=count("ms") / 9,
                    cpu=count("cpu") / 9,
                    ram=max(r["ram"] for r in rs),
                )
            )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
