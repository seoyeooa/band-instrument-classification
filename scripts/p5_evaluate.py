# scripts/p5_evaluate.py
# Evaluate the trained MLP on the TEST videos (never seen in training).
#   - window-level accuracy (each 1-second window)
#   - video-level accuracy (average the window probabilities of one video)
#   - per-class precision / recall / F1
#   - confusion matrix image -> results/confusion_matrix.png
#   - per-video predictions  -> results/test_predictions.csv
#
# Run (from the AI_ML_Python_Final folder):
#   python final_project/scripts/p5_evaluate.py
#   python final_project/scripts/p5_evaluate.py --model best_mlp_seed1.pth
#   python final_project/scripts/p5_evaluate.py --data dataset_upper --model best_mlp_upper.pth
#   python final_project/scripts/p5_evaluate.py --model best_cnn.pth

from pathlib import Path
import sys
import json
import csv

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import build_model

DATA_DIR = ROOT / "data" / "dataset"
if "--data" in sys.argv[:-1]:   # e.g. --data dataset_upper
    DATA_DIR = ROOT / "data" / sys.argv[sys.argv.index("--data") + 1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "best_mlp.pth"
if "--model" in sys.argv[:-1]:
    MODEL_NAME = sys.argv[sys.argv.index("--model") + 1]


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def report(cm, names):
    lines = [f"{'class':8s} precision  recall  f1     support"]
    for i, name in enumerate(names):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        lines.append(f"{name:8s} {prec:9.2f}  {rec:6.2f}  {f1:5.2f}  {cm[i, :].sum():7d}")
    return "\n".join(lines)


def plot_cm(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    X = np.load(DATA_DIR / "X_test.npy")
    y = np.load(DATA_DIR / "y_test.npy")
    vids = np.load(DATA_DIR / "vid_test.npy")

    arch = "cnn" if "cnn" in MODEL_NAME else "mlp"
    model = build_model(arch, X.shape[1], X.shape[2], len(labels))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / MODEL_NAME, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    pred = probs.argmax(1)

    # window level
    cm_w = confusion(y, pred, len(names))
    acc_w = np.trace(cm_w) / cm_w.sum()

    # video level
    rows, vt, vp = [], [], []
    for v in dict.fromkeys(vids):
        m = vids == v
        p = probs[m].mean(0)
        vt.append(int(y[m][0]))
        vp.append(int(p.argmax()))
        rows.append([v, names[vt[-1]], names[vp[-1]], f"{p.max():.2f}", int(m.sum())]
                    + [f"{x:.2f}" for x in p])
    cm_v = confusion(vt, vp, len(names))
    acc_v = np.trace(cm_v) / cm_v.sum()

    print(f"Model: {MODEL_NAME}")
    print(f"\nWindow-level accuracy: {acc_w:.3f} ({np.trace(cm_w)}/{cm_w.sum()} windows)")
    print(report(cm_w, names))
    print(f"\nVideo-level accuracy:  {acc_v:.3f} ({np.trace(cm_v)}/{cm_v.sum()} videos)")
    for r in rows:
        mark = "OK " if r[1] == r[2] else "XX "
        print(f"  {mark}{r[0]:5s} true={r[1]:6s} pred={r[2]:6s} conf={r[3]}  windows={r[4]}")

    tag = "" if MODEL_NAME == "best_mlp.pth" else "_" + Path(MODEL_NAME).stem
    plot_cm(cm_w, names, f"Test windows (acc {acc_w:.2f})", RESULTS_DIR / f"confusion_matrix{tag}.png")
    with open(RESULTS_DIR / f"test_predictions{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "true", "pred", "confidence", "windows"] + [f"p_{n}" for n in names])
        w.writerows(rows)
    with open(RESULTS_DIR / f"metrics{tag}.txt", "w") as f:
        f.write(f"window_acc {acc_w:.4f}\nvideo_acc {acc_v:.4f}\n\n{report(cm_w, names)}\n\n{cm_w}\n")
    print(f"\nSaved -> results/confusion_matrix{tag}.png, test_predictions{tag}.csv, metrics{tag}.txt")


if __name__ == "__main__":
    main()
