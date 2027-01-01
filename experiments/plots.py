"""Graphiques facultatifs. Installer matplotlib dans un environnement d'analyse."""

from pathlib import Path
import json
import matplotlib.pyplot as plt

R = Path("results")
cpu = json.loads((R / "summary.json").read_text())
gpu = json.loads((R / "gpu/summary.json").read_text())
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": "#142944",
    }
)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for ax, nums, title, names in [
    (
        a,
        [r["F1"] for r in cpu[:5]],
        "F1 des alertes à 640 px",
        [r["profile"] for r in cpu[:5]],
    ),
    (
        b,
        [r["fps"] for r in [cpu[1], cpu[6], gpu[1], gpu[6]]],
        "Débit hors interface (images/s)",
        ["CPU 640", "CPU 416", "GPU 640", "GPU 416"],
    ),
]:
    bars = ax.barh(
        names,
        nums,
        color=["#375b89", "#008f88", "#375b89", "#008f88", "#375b89"][: len(nums)],
    )
    ax.invert_yaxis()
    ax.set_title(title, loc="left", pad=14)
    ax.set_xlim(0, max(nums) * 1.25)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.spines["left"].set_visible(False)
fig.savefig(R / "comparison.png", dpi=180)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
a.imshow([[7, 0], [1, 1]], cmap="Blues", vmin=0, vmax=9)
a.set_xticks([0, 1], ["Alerte", "Silence"])
a.set_yticks([0, 1], ["Retrait", "Aucun retrait"])
for i, row in enumerate([[7, 0], [1, 1]]):
    for j, val in enumerate(row):
        a.text(
            j,
            i,
            str(val),
            ha="center",
            va="center",
            fontsize=24,
            color="white" if val == 7 else "#16304b",
        )
a.set_title("Décisions sur neuf scènes")
for case, c in [("fast", "#156896"), ("mask", "#ca553d")]:
    points = json.loads((R / (case + ".json")).read_text())
    b.plot(
        [p[0] for p in points],
        [p[2] for p in points],
        color=c,
        label="Retrait rapide" if case == "fast" else "Occultation longue",
    )
b.axhline(610, ls="--", color="gray", label="Bord de zone")
b.set_title("Dernier centre connu en pixels")
b.set_xlabel("Temps vidéo (s)")
b.legend(loc="lower left", fontsize=10)
b.set_ylim(0, 900)
fig.savefig(R / "decisions.png", dpi=180)
