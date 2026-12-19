# scripts/make_figures.py
# Figures for the report -> results/figs/
#   skeletons.png        one frame of keypoints per class (what the model actually sees)
#   detection_rate.png   share of frames with no person detected, per video
#   experiments.png      test accuracy (mean ± std over 3 seeds) and val accuracy per experiment
#   curve_baseline.png   train vs val accuracy per epoch (baseline MLP, seed 42) -> overfitting
#
# Run (from the AI_ML_Python_Final folder), after p1-p5:
#   python final_project/scripts/make_figures.py

from pathlib import Path
import sys
import subprocess
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

CLASS_COLOR = {"Bass": "#2B6CB0", "Drum": "#C05621", "Guitar": "#2F855A", "Key": "#6B46C1"}
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (16, 18),
         (16, 20), (16, 22), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 29), (29, 31), (28, 30), (30, 32), (0, 11), (0, 12)]


def load(npz):
    a = np.load(npz, allow_pickle=True)["data"].astype(float)
    frames = np.unique(a[:, 0])
    seq = np.zeros((len(frames), 33, 3))
    seq[np.searchsorted(frames, a[:, 0]), a[:, 1].astype(int)] = a[:, 2:5]
    return seq


def skeletons():
    picks = {"Guitar": "G10", "Bass": "B6", "Drum": "D5", "Key": "K3"}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
    for ax, (cls, vid) in zip(axes, picks.items()):
        seq = load(ROOT / "data" / "raw_keypoints" / cls / f"{vid}.npz")
        p = seq[len(seq) // 2]
        for a, b in EDGES:
            ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=CLASS_COLOR[cls], lw=2.5)
        ax.scatter(p[:, 0], p[:, 1], s=10, color="#222")
        ax.set_title(f"{cls} ({vid})", color=CLASS_COLOR[cls], fontweight="bold")
        ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "skeletons.png", dpi=200, transparent=True)
    plt.close(fig)


def detection():
    df = pd.read_csv(ROOT / "results" / "detection_stats.csv")
    df = df.sort_values(["class", "missed_rate"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(11, 3.4))
    colors = [CLASS_COLOR[c] for c in df["class"]]
    ax.bar(range(len(df)), df["missed_rate"] * 100, color=colors)
    ax.set_xticks(range(len(df)), df["video"], rotation=90, fontsize=8)
    ax.set_ylabel("no person (%)")
    for i, (r, v) in enumerate(zip(df["missed_rate"], df["video"])):
        if r >= 0.1:
            ax.text(i, r * 100 + 1, f"{r:.0%}", ha="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLOR.values()]
    ax.legend(handles, CLASS_COLOR.keys(), ncol=4, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "detection_rate.png", dpi=200, transparent=True)
    plt.close(fig)


def experiments():
    names = ["0 Baseline\nMLP", "1 Upper body\n+ normalize", "2 1D CNN\n(final)", "3 Camera angle\nalignment"]
    test = [[0.439, 0.384, 0.335], [0.335, 0.226, 0.433], [0.409, 0.445, 0.366], [0.152, 0.165, 0.189]]
    val = [[0.442, 0.455, 0.370], [0.473, 0.461, 0.527], [0.448, 0.442, 0.406], [0.636, 0.600, 0.642]]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    tm, ts = np.mean(test, 1), np.std(test, 1, ddof=1)
    vm = np.mean(val, 1)
    ax.bar(x - 0.18, vm, 0.36, color="#CBD5E0", label="val (mean)")
    ax.bar(x + 0.18, tm, 0.36, yerr=ts, capsize=4, color="#2B6CB0", label="test (mean ± std)")
    for i in range(len(x)):
        ax.text(x[i] + 0.18, tm[i] + ts[i] + 0.02, f"{tm[i]:.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.text(x[i] - 0.18, vm[i] + 0.02, f"{vm[i]:.3f}", ha="center", fontsize=9, color="#4A5568")
    ax.axhline(0.25, ls="--", color="#A0AEC0", lw=1)
    ax.text(3.55, 0.255, "chance 0.25", fontsize=8, color="#718096", ha="right")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("window accuracy")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "experiments.png", dpi=200, transparent=True)
    plt.close(fig)


def curve():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "p3_train_mlp.py"), "--seed", "42"],
                         capture_output=True, text=True).stdout
    tr = [float(v) for v in re.findall(r"Train Acc: ([\d.]+)", out)]
    va = [float(v) for v in re.findall(r"Val Acc: ([\d.]+)", out)]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ep = range(1, len(tr) + 1)
    ax.plot(ep, tr, color="#2B6CB0", lw=2, label="train")
    ax.plot(ep, va, color="#C05621", lw=2, label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "curve_baseline.png", dpi=200, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    skeletons(); detection(); experiments(); curve()
    print("figures ->", FIG)
